"""Parity subprocess cleanup and timeouts, run independently of the cache and build tests."""
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock

from tests.environment import patched_environment
from tools import parity


class PrebuildProcessTests(unittest.TestCase):
    def test_parity_mains_prebuild_ends_the_run_past_its_limit(self):
        # A quiet Cargo run past the limit is stopped, not waited for: the line loop alone would block. On POSIX its
        # child (a rustc, a build script) has closed stderr and ignores SIGTERM, while Cargo ends on it: the run
        # still ends only once that child is gone too.
        script = "import time; time.sleep(60)"
        pid_file = Path(tempfile.mkdtemp()) / "child.pid"
        self.addCleanup(shutil.rmtree, pid_file.parent, True)
        if os.name == "posix":
            child = ("import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); os.close(2); "
                     f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)")
            script = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(60)"
        with mock.patch.object(parity, "target_packages", return_value={}), \
                mock.patch.object(parity.compile_lock, "GRACE", 2), \
                mock.patch.object(parity, "prebuild_commands", return_value=[[sys.executable, "-c", script]] * 2), \
                mock.patch.object(parity, "sccache_stats", return_value=None), \
                mock.patch.object(parity, "PREBUILD_LIMIT", {"main": 1}), \
                mock.patch.object(parity.compile_lock, "active", return_value=False), \
                patched_environment({"HORIZON_COMPILE_LOCK_ROLE": "main"}), \
                mock.patch("builtins.print") as printed:
            started = time.monotonic()
            with self.assertRaises(SystemExit) as stopped:
                parity.prebuild([], 2)
        self.assertEqual(stopped.exception.code, 1)
        self.assertLess(time.monotonic() - started, 30)
        self.assertEqual(printed.call_args_list[-1].args[0],
                         "::error::The probe prebuild passed its 0 min limit at cargo 1/2 and was stopped there.")
        if os.name == "posix":
            from tests.test_compile_lock import process_gone
            pid = int(pid_file.read_text())
            gone = process_gone(pid)
            if not gone:
                os.kill(pid, 9)
            self.assertTrue(gone, "the child outlived the run's limit")
        # Only parity-main's prebuild has a limit of its own, 240 min: a full prebuild takes over 2 hours even alone.
        # A pull request's has its job's timeout.
        self.assertEqual(parity.PREBUILD_LIMIT, {"main": 240 * 60})

    @unittest.skipUnless(os.name == "posix", "process groups")
    def test_a_cargo_that_closes_its_stderr_still_meets_the_limit(self):
        # Stderr closes long before the limit while Cargo runs on: the deadline stays armed.
        script = "import os, time; os.close(2); time.sleep(60)"
        with mock.patch.object(parity, "target_packages", return_value={}), \
                mock.patch.object(parity.compile_lock, "GRACE", 2), \
                mock.patch.object(parity, "prebuild_commands", return_value=[[sys.executable, "-c", script]]), \
                mock.patch.object(parity, "sccache_stats", return_value=None), \
                mock.patch.object(parity, "PREBUILD_LIMIT", {"main": 2}), \
                mock.patch.object(parity.compile_lock, "active", return_value=False), \
                patched_environment({"HORIZON_COMPILE_LOCK_ROLE": "main"}), \
                mock.patch("builtins.print") as printed:
            started = time.monotonic()
            with self.assertRaises(SystemExit):
                parity.prebuild([], 2)
        self.assertLess(time.monotonic() - started, 30)
        self.assertTrue(printed.call_args_list[-1].args[0].startswith("::error::The probe prebuild passed its"))

    @unittest.skipUnless(os.name == "posix", "process groups and signals")
    def test_a_second_signal_hurries_the_watchdogs_group_stop(self):
        # The limit fires; Cargo dies on SIGTERM, its child (stderr closed, SIGTERM ignored) lives on into the
        # watchdog's grace. A first SIGTERM to parity.py starts its own cleanup, which waits for the
        # watchdog; a second one, once that cleanup is waiting, ends it at once, not when the grace ends,
        # and the child is gone. (That the watchdog's own group stop is hurried is tested in
        # test_compile_lock.) The grace is lengthened here so a shared machine's scheduling delays stay far
        # from it: what is checked is that the second signal ends the wait, not how fast the machine is.
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder, True)
        pid_file = folder / "child.pid"
        waiting_file = folder / "waiting"
        child = ("import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); os.close(2); "
                 f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(120)")
        cargo = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(120)"
        script = textwrap.dedent(f"""
            import sys, threading
            from unittest import mock
            sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
            from tools import parity
            parity.exit_on_termination()
            assert parity.compile_lock.GRACE == 10
            parity.compile_lock.GRACE = 60  # the second signal, not the grace, must end the wait
            waiting_file = {str(waiting_file)!r}
            enter = parity.compile_lock.Hurry.__enter__
            def enter_and_note(self):
                result = enter(self)
                if threading.current_thread() is threading.main_thread():
                    open(waiting_file, "w").close()
                return result
            parity.compile_lock.Hurry.__enter__ = enter_and_note
            parity.PREBUILD_LIMIT = {{"main": 1}}
            with mock.patch.object(parity, "target_packages", return_value={{}}), \\
                    mock.patch.object(parity, "prebuild_commands", return_value=[[sys.executable, "-c", {cargo!r}]]), \\
                    mock.patch.object(parity, "sccache_stats", return_value=None), \\
                    mock.patch.object(parity.compile_lock, "active", return_value=False):
                parity.prebuild([], 2)
        """)
        process = subprocess.Popen([sys.executable, "-c", script], env=dict(os.environ, HORIZON_COMPILE_LOCK_ROLE="main"),
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: (process.poll() is None and process.kill(), process.wait()))
        for _ in range(100):
            if pid_file.exists() and pid_file.read_text():
                break
            time.sleep(0.1)
        pid = int(pid_file.read_text())
        time.sleep(2)  # past the 1 s limit: the watchdog is in its grace
        process.send_signal(signal.SIGTERM)
        # The cleanup waits for the watchdog only once it is in Hurry, where a second signal sets the
        # escalation instead of interrupting it: wait for that rather than guessing a delay.
        for _ in range(300):
            if waiting_file.exists():
                break
            time.sleep(0.1)
        self.assertTrue(waiting_file.exists(), "the cleanup never waited on the watchdog")
        second = time.monotonic()
        process.send_signal(signal.SIGTERM)
        self.assertEqual(process.wait(timeout=120), 128 + signal.SIGTERM)
        # Without the second signal reaching the watchdog, the exit would come at the grace's end, 60 s on.
        self.assertLess(time.monotonic() - second, 30)
        from tests.test_compile_lock import process_gone
        gone = process_gone(pid)
        if not gone:
            os.kill(pid, signal.SIGKILL)
        self.assertTrue(gone, "the child outlived the cleanup")

    @unittest.skipUnless(os.name == "posix", "process groups and signals")
    def test_a_cancelled_prebuild_ends_while_its_cargo_runs_are_quiet(self):
        # Two lanes with a Cargo that prints nothing, a third that waits for its turn, and an armed limit.
        from tests.test_compile_lock import process_gone
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder, True)
        cargo = (f"import os, pathlib, sys, time; file = pathlib.Path({str(folder)!r}, sys.argv[1]); "
                 "part = file.with_suffix('.part'); part.write_text(str(os.getpid())); part.rename(file); "
                 "time.sleep(120)")
        script = textwrap.dedent(f"""
            import sys
            from pathlib import Path
            from unittest import mock
            sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
            from tools import parity
            parity.exit_on_termination()
            commands = [[sys.executable, "-c", {cargo!r}, name] for name in ("one", "two")]
            commands += [[sys.executable, "-c", ""]] * 2
            lanes = [[(1, commands[0])], [(2, commands[1])], [(3, commands[2]), (4, commands[3])]]

            def wait_for_the_turn(turn):
                Path({str(folder / "waits")!r}).touch()
                while True:
                    turn.sleep(1)
            with mock.patch.object(parity, "target_packages", return_value={{}}), \\
                    mock.patch.object(parity, "prebuild_commands", return_value=commands), \\
                    mock.patch.object(parity, "prebuild_lanes", return_value=lanes), \\
                    mock.patch.object(parity.compile_lock.Turn, "yield_if_ahead", wait_for_the_turn), \\
                    mock.patch.object(parity, "sccache_stats", return_value=None), \\
                    mock.patch.object(parity.compile_lock, "active", return_value=False):
                parity.prebuild([], 2)
        """)
        process = subprocess.Popen([sys.executable, "-c", script], env=dict(os.environ, HORIZON_COMPILE_LOCK_ROLE="main"),
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: (process.poll() is None and process.kill(), process.wait()))
        runs, waits = [folder / "one", folder / "two"], folder / "waits"
        deadline = time.monotonic() + 60
        while not all(file.exists() for file in [*runs, waits]) and time.monotonic() < deadline:
            time.sleep(0.1)
        started = [int(run.read_text()) for run in runs]
        for pid in started:
            self.addCleanup(lambda pid=pid: process_gone(pid, 0) or os.kill(pid, signal.SIGKILL))
        process.send_signal(signal.SIGTERM)
        self.assertEqual(process.wait(timeout=60), 128 + signal.SIGTERM)
        for pid in started:
            self.assertTrue(process_gone(pid), "a Cargo run outlived the cleanup")


# A harness that leaves a child behind: the child locks a file, says so, and sleeps; the harness then exits or hangs.
# The lock frees once the child is dead, on every platform (flock, or msvcrt's byte lock).
LEAVING_HARNESS = """
import subprocess, sys, time
from pathlib import Path
held = Path(sys.argv[0]).with_name("held")
child = subprocess.Popen([sys.executable, "-c", '''
import sys, time
sys.path.insert(0, sys.argv[1])
from tools import file_lock
handle = open(sys.argv[2], "w")
file_lock.lock(handle)
open(sys.argv[2] + ".ready", "w").close()
time.sleep(120)
''', str(Path({root!r})), str(held)], stdout=subprocess.DEVNULL)
while not Path(str(held) + ".ready").exists():
    time.sleep(0.05)
if {hang!r}:
    time.sleep(120)
"""


def child_released(held, seconds=30):
    """Whether the left child's lock on held frees within seconds (it is dead)."""
    from tools import file_lock
    deadline = time.monotonic() + seconds
    with open(held, "a") as handle:
        while time.monotonic() < deadline:
            if file_lock.lock(handle, wait=False):
                return True
            time.sleep(0.1)
    return False


class LeftProcessTests(unittest.TestCase):
    """What a harness starts ends with it, whether it exits, crashes or times out (tools/process_tree.py)."""

    def run_harness(self, hang, timeout):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            script = tmp / "test_leaving_parity.py"
            script.write_text(LEAVING_HARNESS.format(root=str(parity.ROOT), hang=hang), encoding="utf-8")
            with mock.patch.object(parity, "STATE_DIR", tmp / "state"), mock.patch.object(parity, "SHARED", tmp / "shared"):
                local = parity.LocalExecutor(1, 1 << 40, timeout)
                self.assertTrue(local.start("leaving", script, False, 0))
                finished, deadline = [], time.monotonic() + 120
                while not finished and time.monotonic() < deadline:
                    finished = local.poll()
                    time.sleep(0.1)
                local.stop()
            self.assertEqual([name for name, *_ in finished], ["leaving"])
            self.assertTrue((tmp / "held.ready").exists())
            self.assertTrue(child_released(tmp / "held"), "the harness's child outlived it")
            return finished[0]

    @unittest.skipUnless(os.name == "nt" or hasattr(os, "waitid"), "macOS before Python 3.13 has no os.waitid")
    def test_a_finished_harness_takes_what_it_left_running(self):
        _, _, passed, *_ = self.run_harness(hang=False, timeout=120)
        self.assertTrue(passed)

    def test_a_timed_out_harness_takes_what_it_started(self):
        _, _, passed, *_ = self.run_harness(hang=True, timeout=5)
        self.assertFalse(passed)
