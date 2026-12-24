"""Exercise the scoreboard verdict with scratch Java and Rust fixture processes."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from tools import test_scoreboard_parity as scoreboard


EMIT = r"""
import json
from pathlib import Path
import sys

stage, inputs, output, change = sys.argv[1:]
cases = [json.loads(line) for line in Path(inputs).read_text(encoding="utf-8").splitlines()]
pack = {"Objectives": [], "PlayerScores": [], "Teams": []}
rows = []
for case in cases:
    row = {"case": case["case"], "pack": pack}
    if stage != "reload":
        row.update(out=[None] * len(case["ops"]), nbt="0a000000", reload=pack, reload_dump={})
        if stage == "rust":
            row["vreload"] = pack
    rows.append(row)

if change == "missing" and stage != "reload":
    rows.pop()
elif change == "rust-missing" and stage == "rust":
    rows.pop()
elif change == "duplicate" and stage != "reload":
    rows[1] = rows[0]
elif change == "reordered" and stage != "reload":
    rows[0], rows[1] = rows[1], rows[0]
elif change == "reload-duplicate" and stage == "reload":
    rows.append(rows[0])
elif change == "short-operations" and stage != "reload":
    rows[0]["out"].pop()
elif change == "oracle-error" and stage == "vanilla":
    rows[0] = {"case": 0, "error": "oracle fixture failed"}
elif change == "reload-error" and stage == "reload":
    rows[0] = {"case": 0, "error": "reload fixture failed"}

Path(output).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
"""


class ScoreboardCoverageTests(unittest.TestCase):
    def run_fixture(self, change, count=3):
        run_process = subprocess.run
        commands = []
        with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            scratch = Path(temp)
            emitter = scratch / "emit.py"
            emitter.write_text(EMIT, encoding="utf-8")

            def fixture_command(command, **kwargs):
                commands.append(list(command))
                if command[-2] == "export":
                    (Path(command[-1]) / "registries.json").write_text('{"custom_stats": []}', encoding="utf-8")
                elif command[-3] in ("run", "reload"):
                    mode = "vanilla" if command[-3] == "run" else "reload"
                    return run_process([sys.executable, emitter, mode, *command[-2:], change], **kwargs)
                elif "scoreboard_fixture" in command:
                    return run_process([sys.executable, emitter, "rust", *command[-3:-1], change], **kwargs)
                return subprocess.CompletedProcess(command, 0)

            stack.enter_context(mock.patch.object(scoreboard.lab, "LOCAL", scratch))
            stack.enter_context(mock.patch.object(
                scoreboard.base, "verify_artifacts",
                return_value=({"minecraft": {"java_major": 25}}, {"server": scratch / "server.jar"}, []),
            ))
            stack.enter_context(mock.patch.object(scoreboard.subprocess, "run", side_effect=fixture_command))
            stack.enter_context(mock.patch.object(scoreboard.subprocess, "check_output",
                                                  return_value=json.dumps({"target_directory": str(scratch)})))
            stack.enter_context(mock.patch.object(sys, "argv", ["test_scoreboard_parity.py", "--count", str(count)]))
            stdout = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stderr = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            status = 0
            try:
                scoreboard.main()
            except SystemExit as error:
                status = error.code if isinstance(error.code, int) else 1
                if isinstance(error.code, str):
                    stderr.write(error.code)
            return status, stdout.getvalue() + stderr.getvalue(), commands

    def test_requires_case_and_operation_coverage(self):
        status, output, _ = self.run_fixture("")
        self.assertEqual(status, 0, output)
        self.assertIn("3/3 scoreboard cases match", output)

        for change, diagnostic in (
            ("missing", "vanilla.jsonl: expected 3 cases, got 2"),
            ("rust-missing", "rust.jsonl: expected 3 cases, got 2"),
            ("duplicate", "vanilla.jsonl: row 2: expected case 1, got 0"),
            ("reordered", "vanilla.jsonl: row 1: expected case 0, got 1"),
            ("reload-duplicate", "vanilla-reload.jsonl: expected 3 cases, got 4"),
            ("short-operations", "operation count, expected"),
        ):
            with self.subTest(change=change):
                status, output, _ = self.run_fixture(change)
                self.assertEqual(status, 1, output)
                self.assertIn(diagnostic, output)
                self.assertNotIn("scoreboard parity ok", output)

    def test_oracle_errors_are_reported(self):
        for change, diagnostic in (
            ("oracle-error", "ORACLE ERROR 0 oracle fixture failed"),
            ("reload-error", "ORACLE ERROR 0 vanilla reload: reload fixture failed"),
        ):
            with self.subTest(change=change):
                status, output, _ = self.run_fixture(change)
                self.assertEqual(status, 1, output)
                self.assertIn(diagnostic, output)

    def test_rejects_nonpositive_count_before_using_engines(self):
        for count in (0, -1):
            with self.subTest(count=count):
                status, output, commands = self.run_fixture("", count)
                self.assertEqual(status, 2, output)
                self.assertEqual(commands, [])
                self.assertIn("--count must be positive", output)
