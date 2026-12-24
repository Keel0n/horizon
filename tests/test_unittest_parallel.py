"""Check parallel discovery and forked test cleanup against unittest behavior."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[1]


PASSING_TEST = """\
import unittest

class FixtureTest(unittest.TestCase):
    def test_passes(self):
        self.assertTrue(True)
"""


class PackageDiscoveryTests(unittest.TestCase):
    def run_cli(self, inputs):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "tools/ci/unittest_parallel.py"
            script.parent.mkdir(parents=True)
            shutil.copyfile(ROOT / "tools/ci/unittest_parallel.py", script)
            for relative, source in inputs.items():
                target = root / "tests" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.encode("utf-8") if isinstance(source, str) else source)

            expected = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
                cwd=root, capture_output=True, encoding="utf-8", timeout=30,
            )
            result = subprocess.run(
                [sys.executable, str(script), "--jobs", "2"],
                cwd=root, capture_output=True, encoding="utf-8", timeout=30,
            )
        return expected, result

    def test_cli_discovers_package_initializers_and_honors_load_tests(self):
        load_tests = """\
import unittest

def load_tests(loader, tests, pattern):
    def selected_by_hook():
        if pattern != "test*.py":
            raise AssertionError(f"unexpected discovery pattern: {pattern}")
    return unittest.TestSuite([unittest.FunctionTestCase(selected_by_hook)])
"""
        hidden_test = """\
import unittest

class HiddenTest(unittest.TestCase):
    def test_left_out_by_the_hook(self):
        self.assertTrue(True)
"""
        inputs = {
            "test_regular.py": PASSING_TEST,
            "plain_package/__init__.py": PASSING_TEST,
            "plain_package/test_nested.py": PASSING_TEST,
            "plain_package/inner/__init__.py": PASSING_TEST,
            "hook_package/__init__.py": load_tests,
            "hook_package/test_unselected.py": hidden_test,
            "hook_package/inner/__init__.py": "",
            "hook_package/inner/test_deeper.py": hidden_test,
        }
        expected, result = self.run_cli(inputs)
        self.assertEqual(expected.returncode, 0, expected.stderr)
        self.assertIn("Ran 5 tests", expected.stderr)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # A plain tree stays one group. The hook's skipped child module and package run separately.
        self.assertIn("Ran 7 tests in 5", result.stdout)
        self.assertRegex(result.stdout, r"plain_package \(3 tests,")
        self.assertRegex(result.stdout, r"hook_package \(1 tests,")
        self.assertRegex(result.stdout, r"hook_package\.test_unselected \(1 tests,")
        self.assertRegex(result.stdout, r"hook_package\.inner \(1 tests,")
        self.assertRegex(result.stdout, r"test_regular \(1 tests,")

    def test_cli_runs_module_tests_hidden_by_an_indirect_package_hook(self):
        inputs = {
            "test_regular.py": PASSING_TEST,
            "package/__init__.py": "from .support import *\n",
            "package/support.py": "import unittest\ndef load_tests(loader, tests, pattern):\n"
                                  "    return unittest.TestSuite()\n",
            "package/test_hidden.py": PASSING_TEST.replace("self.assertTrue(True)", 'self.fail("hidden failure")'),
        }

        expected, result = self.run_cli(inputs)
        self.assertEqual(expected.returncode, 0, expected.stderr)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("FAILED: package.test_hidden", result.stdout)
        self.assertIn("AssertionError: hidden failure", result.stdout)

    def test_cli_runs_initializers_hidden_by_nested_package_hooks(self):
        initializer = PASSING_TEST + """
def load_tests(loader, tests, pattern):
    if pattern != "test*.py":
        raise AssertionError(f"unexpected discovery pattern: {pattern}")
    tests.addTest(unittest.FunctionTestCase(lambda: None))
    return tests
"""
        inputs = {
            "package/__init__.py": initializer,
            "package/inner/__init__.py": initializer,
            "package/inner/test_plain.py": PASSING_TEST,
            "package/inner/deeper/__init__.py": PASSING_TEST.replace(
                "self.assertTrue(True)", 'self.fail("nested initializer failed")',
            ),
        }

        expected, result = self.run_cli(inputs)
        self.assertEqual(expected.returncode, 0, expected.stderr)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertRegex(result.stdout, r"package\.inner \(2 tests,")
        self.assertIn("FAILED: package.inner.deeper", result.stdout)
        self.assertIn("AssertionError: nested initializer failed", result.stdout)

    def test_cli_accepts_a_latin1_package_initializer(self):
        initializer = "# coding: latin-1\n# caf\xe9\n" + PASSING_TEST
        expected, result = self.run_cli({"package/__init__.py": initializer.encode("latin-1")})
        self.assertEqual(expected.returncode, 0, expected.stderr)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Ran 1 test", expected.stderr)
        self.assertRegex(result.stdout, r"package \(1 tests,")


@unittest.skipUnless(hasattr(os, "fork"), "needs fork")
class ForkedChildExitTests(unittest.TestCase):
    def test_child_runs_atexit_handlers_before_exiting(self):
        # A module that made scratch folders through tools.lab leaves them behind if the child's
        # os._exit skips atexit; the handler here stands in for that cleanup.
        script = textwrap.dedent(
            """
            import atexit, os, sys, tempfile
            sys.path.insert(0, "tools/ci")
            import unittest_parallel
            read, write = os.pipe()
            atexit.register(lambda: os.write(write, b"ran"))
            output = tempfile.TemporaryFile(mode="w+")
            pid = os.fork()
            if pid == 0:
                unittest_parallel.child(["no_such_module"], output)
            os.close(write)
            os.waitpid(pid, 0)
            sys.exit(0 if os.read(read, 3) == b"ran" else 1)
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
