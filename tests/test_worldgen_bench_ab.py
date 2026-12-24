"""Offline CLI checks for the worldgen A/B benchmark."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TOOL = Path(__file__).resolve().parents[1] / "tools" / "worldgen_bench_ab.py"
OUTPUT_HASH = "a" * 64


def analyze(results):
    return subprocess.run(
        [sys.executable, str(TOOL), "--analyze-only", str(results)],
        capture_output=True,
        text=True,
    )


class AnalyzeOnlyTests(unittest.TestCase):
    def test_callgrind_metadata_requires_instruction_counts_for_both_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            for arm, ir in (("base", 100), ("branch", 90)):
                (results / f"callgrind-{arm}.meta.json").write_text(json.dumps({
                    "arm": arm, "exit_code": 0, "output_sha256": OUTPUT_HASH,
                }), encoding="utf-8")
                (results / f"callgrind-{arm}.json").write_text(json.dumps({
                    "tool": "callgrind", "ir_total": ir,
                }), encoding="utf-8")

            complete = analyze(results)
            self.assertEqual(complete.returncode, 0, complete.stderr)
            self.assertIn("Ir delta (branch-base): -10 (-10.00%)", complete.stdout)

            for arm in ("base", "branch"):
                (results / f"callgrind-{arm}.json").unlink()
                with self.subTest(removed_through=arm):
                    incomplete = analyze(results)
                    self.assertEqual(incomplete.returncode, 1, incomplete.stdout + incomplete.stderr)
                    self.assertIn("callgrind JSON missing for an arm", incomplete.stdout)

    def test_wall_only_results_need_no_callgrind_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            for seq, (arm, wall_s) in enumerate((("base", 1.0), ("branch", 0.9))):
                stem = f"{seq}-{arm}"
                (results / f"{stem}.meta.json").write_text(json.dumps({
                    "arm": arm, "seq": seq, "exit_code": 0, "output_sha256": OUTPUT_HASH,
                }), encoding="utf-8")
                (results / f"{stem}.stdout").write_text(
                    "BENCH " + json.dumps({"wall_s": wall_s, "chunks": 1}),
                    encoding="utf-8",
                )
            wall = analyze(results)

        self.assertEqual(wall.returncode, 0, wall.stdout + wall.stderr)
        self.assertIn("branch vs base median ns/chunk delta -10.00%", wall.stdout)
        self.assertNotIn("callgrind JSON missing", wall.stdout)


if __name__ == "__main__":
    unittest.main()
