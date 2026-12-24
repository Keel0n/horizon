"""Launcher benchmark comparisons find status and timing beside each run."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools" / "launcher_perf.py"


class LauncherPerfTests(unittest.TestCase):
    def test_comparison_reads_sidecars_in_a_directory_with_a_stdout_suffix(self):
        with tempfile.TemporaryDirectory() as folder:
            results = Path(folder) / "capture.stdout"
            results.mkdir()
            for side, sample, status in (("base", 100, 0), ("branch", 25, 7)):
                stem = results / f"pair1-{side}"
                stem.with_suffix(".stdout").write_text(json.dumps({"startup": {"samples": [sample], "median": sample}}))
                stem.with_suffix(".wall").write_text("0.25\n")
                stem.with_suffix(".exit").write_text(f"{status}\n")

            run = subprocess.run([sys.executable, str(TOOL), "--from-results", str(results)],
                                 capture_output=True, text=True, timeout=15)
            self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
            self.assertIn("pair1-branch.stdout exited with status 7", run.stdout + run.stderr)
            report = json.loads((results / "comparison.json").read_text())
            self.assertEqual(report["base"]["wall"]["samples"], [0.25])
            self.assertEqual(report["branch"]["wall"]["samples"], [])
            self.assertIsNone(report["phases"]["startup"]["delta_pct"])


if __name__ == "__main__":
    unittest.main()
