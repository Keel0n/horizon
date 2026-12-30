"""Resource-backed test processes receive private, disposable homes."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import zlib
from unittest.mock import patch

from tools import lab
from tools.ci import ignored_tests


class IgnoredTestsHomeTest(unittest.TestCase):
    def test_each_process_gets_fresh_homes_without_changing_the_parent(self):
        homes = []

        def execute(command, **kwargs):
            env = kwargs["env"]
            home = Path(env["HORIZON_HOME"])
            self.assertTrue(home.is_dir())
            self.assertFalse((home / "fixture-state").exists())
            (home / "fixture-state").touch()
            self.assertEqual(env["HORIZON_TEST_RESOURCES"], "prepared-fixture")
            for key in ("HORIZON_LAUNCHER_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME"):
                self.assertTrue(Path(env[key]).is_dir())
                self.assertEqual(Path(env[key]).parent, home.parent)
            for key in ("HORIZON_LAUNCHER_TRASH", "HORIZON_LAUNCHER_CLIPBOARD", "HORIZON_LAUNCHER_DESKTOP"):
                self.assertEqual(Path(env[key]).parent, home.parent)
            homes.append(home)
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    "     Running unittests src/lib.rs (target/debug/deps/example)\n"
                    "running 1 test\n"
                    "test fixture ... ok\n"
                    "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured;\n"
                ),
            )

        with patch.dict(os.environ, HORIZON_HOME="parent-home", HORIZON_TEST_RESOURCES="prepared-fixture"):
            with patch.object(ignored_tests.lab, "game_env", wraps=lab.game_env) as sandbox:
                with patch.object(ignored_tests.subprocess, "run", side_effect=execute):
                    for _ in range(2):
                        self.assertEqual(ignored_tests.run("horizon-client", []), {"fixture": True})
                        self.assertEqual(os.environ["HORIZON_HOME"], "parent-home")
                self.assertEqual(sandbox.call_count, 2)
            self.assertNotEqual(homes[0], homes[1])
            self.assertTrue(all(not home.parent.exists() for home in homes))

    def test_one_process_each_runs_with_a_game_env_environment(self):
        environments = []
        homes = []
        case = self

        class FakeProcess:
            def __init__(self, command, **kwargs):
                env = kwargs["env"]
                environments.append(env)
                home = Path(env["HORIZON_HOME"])
                case.assertTrue(home.is_dir())
                case.assertFalse((home / "fixture-state").exists())
                (home / "fixture-state").touch()
                case.assertEqual(env["HORIZON_FAKE_NEEDS"], "prepared-fixture")
                # The parent's homes are overridden, not reused across processes.
                case.assertNotEqual(env["HORIZON_HOME"], "parent-home")
                case.assertNotEqual(env["XDG_DATA_HOME"], "parent-xdg")
                case.assertNotEqual(env["HORIZON_LAUNCHER_TRASH"], "parent-trash")
                for key in ("HORIZON_LAUNCHER_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME"):
                    case.assertTrue(Path(env[key]).is_dir())
                    case.assertEqual(Path(env[key]).parent, home.parent)
                for key in ("HORIZON_LAUNCHER_TRASH", "HORIZON_LAUNCHER_CLIPBOARD", "HORIZON_LAUNCHER_DESKTOP"):
                    case.assertEqual(Path(env[key]).parent, home.parent)
                homes.append(home)
                self.stdout = [
                    "test fixture ... ok\n",
                    "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; "
                    "8 filtered out; finished in 0.00s\n",
                ]

            def wait(self):
                return 0

        command = ["cargo", "test", "-p", "horizon-client", "--lib", "--", "--exact", "fixture"]
        with patch.dict(os.environ, HORIZON_FAKE_NEEDS="prepared-fixture", HORIZON_HOME="parent-home",
                        XDG_DATA_HOME="parent-xdg", HORIZON_LAUNCHER_TRASH="parent-trash"):
            os.environ.pop("RUST_MIN_STACK", None)
            with patch.object(ignored_tests, "needs_commands", return_value=[command]):
                with patch.object(ignored_tests.subprocess, "Popen", FakeProcess):
                    self.assertEqual(ignored_tests.run_one_process_each("HORIZON_FAKE_NEEDS"), 0)
                self.assertEqual(environments[0]["HORIZON_FAKE_NEEDS"], "prepared-fixture")
                self.assertEqual(environments[0]["RUST_MIN_STACK"], "16777216")
                # The scratch folder went away with the process it served.
                self.assertFalse(homes[0].parent.exists())
                self.assertEqual(os.environ["HORIZON_HOME"], "parent-home")
                # A caller's explicit stack still wins over the game_env default.
                os.environ["RUST_MIN_STACK"] = "33554432"
                with patch.object(ignored_tests.subprocess, "Popen", FakeProcess):
                    self.assertEqual(ignored_tests.run_one_process_each("HORIZON_FAKE_NEEDS"), 0)
            self.assertEqual(environments[1]["RUST_MIN_STACK"], "33554432")
            self.assertNotEqual(homes[0], homes[1])
            self.assertTrue(all(not home.parent.exists() for home in homes))


class NeedsFooterTest(unittest.TestCase):
    def test_inherited_nocapture_does_not_expose_test_body_output(self):
        test = "fixture::expected"
        selected = f"test {test} ... ok"
        good = ("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; "
                "8 filtered out; finished in 0.00s")
        # Captured libtest output is a complete parent record. In no-capture mode
        # printing during the test splits that record, and a nested invocation can
        # expose another passing record with the parent's exact test name.
        cases = (
            ("printing", [f"test {test} ... diagnostic from the body", "ok", good]),
            ("nested", [selected, good, selected, good]),
        )
        with tempfile.TemporaryDirectory() as directory:
            for label, uncaptured in cases:
                for setting in ("1", "0"):
                    with self.subTest(label=label, setting=setting):
                        script = (
                            "import os; "
                            "assert os.environ['RUST_TEST_THREADS'] == '1'; "
                            "assert os.environ['HORIZON_FAKE_NEEDS'] == 'fixture'; "
                            f"print({chr(10).join(uncaptured)!r} if "
                            "os.environ.get('RUST_TEST_NOCAPTURE', '0') != '0' else "
                            f"{chr(10).join([selected, good])!r})"
                        )
                        command = [sys.executable, "-c", script, "-p", "horizon-core", "--exact", test]
                        report = Path(directory) / f"{label}-{setting}.json"
                        with patch.dict(os.environ, HORIZON_FAKE_NEEDS="fixture",
                                        RUST_TEST_NOCAPTURE=setting, RUST_TEST_THREADS="1"), \
                                patch.object(ignored_tests, "needs_commands", return_value=[command]), \
                                contextlib.redirect_stdout(io.StringIO()):
                            result = ignored_tests.run_one_process_each("HORIZON_FAKE_NEEDS", report=report)
                            self.assertEqual(os.environ["RUST_TEST_NOCAPTURE"], setting)
                            self.assertEqual(os.environ["RUST_TEST_THREADS"], "1")
                        self.assertEqual(result, 0)
                        verdict = json.loads(report.read_text(encoding="utf-8"))
                        self.assertEqual(verdict["passed"], [{"package": "horizon-core", "test": test}])
                        self.assertEqual(verdict["problems"], [])

    def test_exact_selected_result_and_complete_final_footer_are_required(self):
        test = "fixture::expected"
        selected = f"test {test} ... ok"
        good = ("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; "
                "8 filtered out; finished in 0.00s")
        zero = good.replace("1 passed", "0 passed")
        mixed = good.replace("0 ignored", "1 ignored")
        cases = (
            ("valid", ["running 1 test", selected, good, ""], 0, 0),
            ("child_then_valid", ["test fixture::child ... ok", good, selected, good], 0, 0),
            ("interleaved", ["test fixture::child ... ok " + selected, good], 0, 0),
            ("should_panic", [f"test {test} - should panic ... ok", good], 0, 0),
            ("child_then_zero", ["test fixture::child ... ok", good, "running 0 tests", zero], 0, 1),
            ("selected_then_zero", [selected, good, zero], 0, 1),
            ("mixed", [selected, mixed], 0, 1),
            ("malformed", [selected, "test result: ok. 1 passed;"], 0, 1),
            ("missing_footer", [selected], 0, 1),
            ("child_only", ["test fixture::child ... ok", good], 0, 1),
            ("wrong_identity", ["test fixture::other ... ok", good], 0, 1),
            ("duplicate_selected", [selected, selected, good], 0, 1),
            ("failed_selected", [f"test {test} ... FAILED", good], 0, 1),
            ("zero_only", [zero], 0, 1),
            ("nonzero", [selected, good], 1, 1),
        )
        with tempfile.TemporaryDirectory() as directory:
            for label, lines, code, expected in cases:
                with self.subTest(label=label):
                    # An actual subprocess supplies controlled libtest output. No Cargo,
                    # game resources, or test executables are needed for this runner check.
                    script = f"import sys; print({chr(10).join(lines)!r}); sys.exit({code})"
                    command = [sys.executable, "-c", script, "-p", "horizon-core", "--exact", test]
                    report = Path(directory) / f"{label}.json"
                    with patch.dict(os.environ, HORIZON_FAKE_NEEDS="fixture"), \
                            patch.object(ignored_tests, "needs_commands", return_value=[command]), \
                            contextlib.redirect_stdout(io.StringIO()):
                        result = ignored_tests.run_one_process_each("HORIZON_FAKE_NEEDS", report=report)
                    self.assertEqual(result, expected)
                    verdict = json.loads(report.read_text(encoding="utf-8"))
                    entry = {"package": "horizon-core", "test": test}
                    self.assertEqual(verdict["passed"], [entry] if expected == 0 else [])
                    self.assertEqual(verdict["problems"], [] if expected == 0 else [
                        {**entry, "kind": "failed", "panic": None, "policy": None}])
                    self.assertEqual(verdict["incomplete"], [])


class LegsTest(unittest.TestCase):
    NAMES = ("suite::alpha", "suite::beta", "suite::gamma", "fixture",
             "sector::tests::survives_harsh_crashes", "sector::tests::conforms")

    def test_every_test_belongs_to_exactly_one_leg(self):
        # The documented hash contract, derived independently of in_leg: crc32(name) % count is the leg index.
        for count in (1, 2, 3, 4):
            for name in self.NAMES:
                owner = zlib.crc32(name.encode()) % count + 1
                self.assertEqual([n for n in range(1, count + 1) if ignored_tests.in_leg(name, n, count)], [owner])
        self.assertTrue(all(ignored_tests.in_leg(name, None, None) for name in self.NAMES))

class FailureDiagnosticsTest(unittest.TestCase):
    def test_latest_panic_for_a_name_wins_and_context_cap_still_bounds_new_names(self):
        path = "crates/fixture/src/lib.rs"
        locations = {}
        output = (
            "test suite::case ... FAILED\n"
            "test suite::other ... FAILED\n"
            f"thread 'suite::case' panicked at {path}:1:1:\n"
            "explicit deliberate panic\n"
            f"thread 'suite::case' panicked at {path}:3:2:\n"
            "assertion `left == right` failed\n"
            " left: PRIVATE\n"
            " right: PRIVATE\n"
            f"thread 'suite::other' panicked at {path}:2:1:\n"
            "attempt to divide by zero\n"
        )
        # One retained context: the deliberate panic fills it, so the later
        # assertion panic for the same name proves replacement is not counted
        # against the cap, while the new name is still skipped.
        with patch.object(ignored_tests, "tracked_rust_paths", return_value={path}), \
                patch.object(ignored_tests, "source_lines", return_value=["", "", ""]), \
                patch.object(ignored_tests, "DIAGNOSTIC_CONTEXTS", 1), \
                patch.object(ignored_tests, "_active_budget", None), \
                patch.object(ignored_tests, "_panic_locations", locations), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            ignored_tests.failure_diagnostics(output)
        shown = log.getvalue()
        self.assertIn("  failed test: suite::case\n"
                      f"  panicked at {path}:3:2\n"
                      "  panic reason: assertion equality failed; payload withheld (resource privacy)\n", shown)
        self.assertNotIn(f"panicked at {path}:1:1", shown)
        self.assertNotIn("PRIVATE", shown)
        self.assertEqual(locations["suite::case"], f"{path}:3:2")
        self.assertIn("  failed test: suite::other\n  panic context missing from captured output\n", shown)
        self.assertIn("1 contexts skipped (retention bound)", shown)


if __name__ == "__main__":
    unittest.main()
