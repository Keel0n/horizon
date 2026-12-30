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

errors = {
    ("oracle-error", "vanilla"): "oracle fixture failed",
    ("reload-error", "reload"): "reload fixture failed",
    ("oracle-error-with-missing-vanilla", "vanilla"): "oracle fixture failed",
    ("both-errors-with-missing-rust", "vanilla"): "oracle fixture failed",
    ("both-errors-with-missing-rust", "rust"): "Rust fixture failed",
    ("reload-error-with-missing-reload", "reload"): "reload fixture failed",
    ("rust-error", "rust"): "Rust fixture failed",
}
if error := errors.get((change, stage)):
    rows[0] = {"case": 0, "error": error}
if (change, stage) in {
    ("oracle-error-with-missing-vanilla", "vanilla"),
    ("both-errors-with-missing-rust", "rust"),
    ("reload-error-with-missing-reload", "reload"),
}:
    rows.pop()

if change.startswith("late-rust-error") or change == "many-vanilla-errors":
    if stage == "vanilla":
        for case in range(6 if change == "many-vanilla-errors" else 5):
            rows[case] = {"case": case, "error": f"vanilla fixture failed at case {case}"}
    elif stage == "rust" and change.startswith("late-rust-error"):
        rows[5] = {"case": 5, "error": "late Rust fixture failed"}
        if change == "late-rust-error-missing":
            rows.pop()
        elif change == "late-rust-error-reordered":
            rows[5], rows[6] = rows[6], rows[5]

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
            ("rust-error", "ORACLE ERROR 0 horizon: Rust fixture failed"),
            ("reload-error", "ORACLE ERROR 0 vanilla reload: reload fixture failed"),
        ):
            with self.subTest(change=change):
                status, output, _ = self.run_fixture(change)
                self.assertEqual(status, 1, output)
                self.assertIn(diagnostic, output)

    def test_coverage_failure_keeps_available_oracle_errors(self):
        for change, filename, diagnostics in (
            ("oracle-error-with-missing-vanilla", "vanilla.jsonl", ("ORACLE ERROR 0 oracle fixture failed",)),
            ("both-errors-with-missing-rust", "rust.jsonl",
             ("ORACLE ERROR 0 oracle fixture failed", "ORACLE ERROR 0 horizon: Rust fixture failed")),
            ("reload-error-with-missing-reload", "vanilla-reload.jsonl",
             ("ORACLE ERROR 0 vanilla reload: reload fixture failed",)),
        ):
            with self.subTest(change=change):
                status, output, _ = self.run_fixture(change)
                self.assertEqual(status, 1, output)
                self.assertIn(f"{filename}: expected 3 cases, got 2", output)
                self.assertNotIn("scoreboard parity ok", output)
                for diagnostic in diagnostics:
                    self.assertIn(diagnostic, output)

    def test_early_exit_reports_horizon_error_after_five_vanilla_errors(self):
        for change, coverage in (
            ("late-rust-error", None),
            ("late-rust-error-missing", "rust.jsonl: expected 7 cases, got 6"),
            ("late-rust-error-reordered", "rust.jsonl: row 6: expected case 5, got 6"),
        ):
            with self.subTest(change=change):
                status, output, _ = self.run_fixture(change, count=7)
                self.assertEqual(status, 1, output)
                for case in range(5):
                    self.assertIn(f"ORACLE ERROR {case} vanilla fixture failed at case {case}", output)
                self.assertIn("ORACLE ERROR 5 horizon: late Rust fixture failed", output)
                if coverage:
                    self.assertIn(coverage, output)

    def test_completed_comparison_limits_oracle_error_details(self):
        status, output, _ = self.run_fixture("many-vanilla-errors", count=7)
        self.assertEqual(status, 1, output)
        self.assertEqual(output.count("ORACLE ERROR "), 5, output)
        self.assertIn("6 oracle errors", output)

    def test_rejects_nonpositive_count_before_using_engines(self):
        for count in (0, -1):
            with self.subTest(count=count):
                status, output, commands = self.run_fixture("", count)
                self.assertEqual(status, 2, output)
                self.assertEqual(commands, [])
                self.assertIn("--count must be positive", output)
