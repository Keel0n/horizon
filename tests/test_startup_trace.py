import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from tools import startup_trace


class StartupTraceTests(unittest.TestCase):
    def test_steps_and_marks_from_the_games_lines(self):
        lines = [
            '{"ph":"M","name":"thread_name","pid":1,"tid":1,"args":{"name":"main"}}',
            '{"pid":1,"tid":1,"ph":"X","name":"renderer.boot","ts":20000,"dur":150000}',
            '{"ph":"M","name":"thread_name","pid":1,"tid":2,"args":{"name":"world-loader"}}',
            '{"pid":1,"tid":2,"ph":"X","name":"ui.load","ts":5000,"dur":400000}',
            '{"pid":1,"tid":1,"ph":"i","s":"g","name":"title.shown","ts":450000}',
            '{"pid":1,"tid":1,"ph":"i","s":"g","name":"title.shown","ts":900000}',
            # A counter track (the world's fill) is Perfetto's, not a step.
            '{"pid":1,"tid":1,"ph":"C","name":"world.fill","ts":950000,"args":{"resident":9}}',
            '{"pid":1,"tid":1,"ph":"X","name":"torn',
        ]
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "trace.jsonl"
            path.write_text("\n".join(lines))
            steps, marks = startup_trace.summarize(startup_trace.read_trace(path))
        self.assertEqual(steps, [(5.0, 405.0, "ui.load", "world-loader"),
                                 (20.0, 170.0, "renderer.boot", "main")])
        # The first time a mark happened.
        self.assertEqual(marks, {"title.shown": 450.0})

    def test_p95_is_nearest_rank_when_the_count_is_a_multiple_of_twenty(self):
        runs = [[(0.0, float(value), "step", "main") for value in range(1, 21)]]
        self.assertEqual(startup_trace.step_stats(runs)["step"]["p95_ms"], 19.0)

    def test_a_missing_trace_has_no_events(self):
        self.assertEqual(startup_trace.read_trace("/nonexistent/trace.jsonl"), [])

    def test_step_stats_aggregate_named_durations(self):
        runs = [
            [(0.0, 10.0, "core.assets", "main"), (0.0, 4.0, "rest.recipes", "rest")],
            [(0.0, 14.0, "core.assets", "main"), (0.0, 6.0, "rest.recipes", "rest")],
        ]
        self.assertEqual(
            startup_trace.step_stats(runs),
            {
                "core.assets": {"n": 2, "median_ms": 12.0, "p95_ms": 14.0, "total_ms": 24.0},
                "rest.recipes": {"n": 2, "median_ms": 5.0, "p95_ms": 6.0, "total_ms": 10.0},
            },
        )


class ServerStartupTraceTests(unittest.TestCase):
    def test_cli_fails_when_an_arm_has_no_sample(self):
        tool = pathlib.Path(startup_trace.__file__).with_name("server_startup_trace.py")
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp).resolve()
            if os.name == "nt":
                good, bad = root / "good.cmd", root / "bad.cmd"
                good.write_text("@echo off\necho Done ^(0.125s^)\nset /p STOP=\n", encoding="ascii")
                bad.write_text("@echo off\nexit /b 17\n", encoding="ascii")
            else:
                good, bad = root / "good.sh", root / "bad.sh"
                good.write_text("#!/bin/sh\necho 'Done (0.125s)'\nread stop\n", encoding="ascii")
                bad.write_text("#!/bin/sh\nexit 17\n", encoding="ascii")
                good.chmod(0o755)
                bad.chmod(0o755)

            for binaries, expected_status in (([good], 0), ([bad], 1), ([good, bad], 1)):
                with self.subTest(binaries=[binary.name for binary in binaries]):
                    command = [sys.executable, str(tool), "--runs", "1", "--timeout", "10",
                               "--resources", str(root)]
                    for binary in binaries:
                        command.extend(["--bin", str(binary)])
                    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "TMPDIR": str(root),
                           "TEMP": str(root), "TMP": str(root)}
                    run = subprocess.run(command, cwd=root, env=env, encoding="utf-8",
                                         capture_output=True, timeout=30)
                    self.assertEqual("server says 0.125 s (n=1)" in run.stdout, good in binaries, run.stdout)
                    self.assertEqual("no run reached Done" in run.stdout, bad in binaries, run.stdout)
                    self.assertEqual(run.returncode, expected_status, run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
