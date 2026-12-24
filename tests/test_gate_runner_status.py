"""Exercise the gate verdict with a real scratch parity subprocess."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from tools import gate


WORKER = """
import json
import os
from pathlib import Path
import sys

report = Path(".local/parity-runner/last-run.json")
report.parent.mkdir(parents=True, exist_ok=True)
report.write_text(json.dumps({
    "run": os.environ["PARITY_RUN_ID"],
    "failed": json.loads(sys.argv[2]),
}), encoding="utf-8")
raise SystemExit(int(sys.argv[1]))
"""


class GateRunnerStatusTests(unittest.TestCase):
    def test_completion_report_does_not_hide_unexpected_runner_exit(self):
        cases = [
            (0, [], 0),
            (1, ["known#1"], 0),
            (1, ["unknown"], 1),
            (1, [], 1),
            (2, [], 1),
            (2, ["known#1"], 1),
        ]
        for runner_status, failures, expected in cases:
            with self.subTest(runner_status=runner_status, failures=failures), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                result = root / ".local/gate.json"
                command = [sys.executable, "-c", WORKER, str(runner_status), json.dumps(failures)]
                with mock.patch.object(gate, "ROOT", root), \
                        mock.patch.object(gate, "RESULT", result), \
                        mock.patch.object(gate, "head", return_value="fixture"), \
                        mock.patch.object(gate, "steps", return_value=[("vanilla harnesses", command)]), \
                        mock.patch.object(sys, "argv", ["gate.py", "--known-failures", "known"]), \
                        contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(gate.main(), expected, output.getvalue())
                report = json.loads(result.read_text(encoding="utf-8"))
                self.assertEqual(report["passed"], expected == 0)
                if runner_status != 0 and (runner_status != 1 or not failures):
                    self.assertIn(f"runner exited with status {runner_status}", output.getvalue())
