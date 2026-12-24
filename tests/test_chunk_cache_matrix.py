import os
import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .environment import workflow_bash
else:
    from environment import workflow_bash


BASH = workflow_bash()
SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "chunk_cache_matrix.sh"


@unittest.skipUnless(BASH, "needs a native Bash")
class ChunkCacheMatrixTests(unittest.TestCase):
    def test_validates_all_scenarios_before_starting_any_benchmark(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = root / "calls"
            stub = root / "python3"
            stub.write_bytes(
                b'#!/usr/bin/env bash\n'
                b'printf "%s\\t" "$@" >> "$BENCH_CALLS"\n'
                b'printf "\\n" >> "$BENCH_CALLS"\n'
            )
            stub.chmod(0o755)
            env = {
                **os.environ,
                "PATH": f"{root}{os.pathsep}{os.environ['PATH']}",
                "BENCH_CALLS": calls.as_posix(),
            }
            out = root / "results"
            command = [BASH, str(SCRIPT), "1", str(out), "base=unused"]

            with self.subTest("unknown scenario after a valid one"):
                result = subprocess.run(
                    [*command, "solo", "slolo"], env=env, capture_output=True, text=True, timeout=15,
                )
                self.assertIn("unknown scenario slolo", result.stderr)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(calls.exists())
                self.assertFalse(out.exists())

            calls.unlink(missing_ok=True)
            with self.subTest("valid scenarios stay in the requested order"):
                result = subprocess.run(
                    [*command, "solo", "clust4"], env=env, capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual([line.split("\t")[3:7] for line in calls.read_text().splitlines()], [
                    ["--bots", "1", "--behaviour", "explore"],
                    ["--bots", "4", "--behaviour", "walk"],
                ])
