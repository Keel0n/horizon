"""Exercise the command-order generator with synthetic command-tree exports."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools/generate_command_order.py"


class CommandOrderTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.output = self.root / "order.rs"

    def generate(self, reference, candidate):
        left, right = self.root / "reference.json", self.root / "candidate.json"
        left.write_text(json.dumps(reference), encoding="utf-8")
        right.write_text(json.dumps(candidate), encoding="utf-8")
        return subprocess.run([sys.executable, TOOL, left, right, "--out", self.output],
                              cwd=self.root, capture_output=True, encoding="utf-8", timeout=20)

    def test_root_order_does_not_determine_whether_to_generate(self):
        children = {"alpha": {"children": {"first": {}, "second": {}}}, "beta": {}}
        reference = {"children": children}
        nested_row = '("alpha", &["first", "second"]),'
        root_row = '("", &["alpha", "beta"]),'
        for root_order, nested_order, expected in (
            (["beta", "alpha"], ["second", "first"], [root_row, nested_row]),
            (["alpha", "beta"], ["second", "first"], [nested_row]),
            (["alpha", "beta"], ["first", "second"], []),
        ):
            with self.subTest(root_order=root_order, nested_order=nested_order):
                candidate = {"children": {"alpha": {**children["alpha"], "order": nested_order}, "beta": {}},
                             "order": root_order}
                result = self.generate(reference, candidate)
                self.assertEqual(result.returncode, 0, result.stderr)
                lines = self.output.read_text(encoding="utf-8").splitlines()
                self.assertEqual([line.strip() for line in lines if line.lstrip().startswith('("')], expected)

    def test_missing_or_invalid_order_does_not_write_output(self):
        reference = {"children": {"alpha": {}}}
        for candidate, location in (
            ({"children": {"alpha": {}}}, "<root>"),
            ({"children": {"alpha": {}}, "order": "alpha"}, "<root>"),
            ({"children": {"alpha": {}}, "order": ["alpha", "alpha"]}, "<root>"),
            ({"children": {"alpha": {"children": []}}, "order": ["alpha"]}, "alpha"),
        ):
            with self.subTest(candidate=candidate):
                result = self.generate(reference, candidate)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn(f"candidate.json: {location}:", result.stderr)
                self.assertFalse(self.output.exists())
