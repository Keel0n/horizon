"""CLI coverage for comparing symbols in small WebAssembly modules."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/ci/wasm_names.py"
HEADER = b"\0asm\x01\0\0\0"


def module(export=b"f", imported=b"f"):
    # One () -> () function type, one function imported from env, and its export.
    return (HEADER + b"\x01\x04\x01\x60\0\0" +
            b"\x02\x09\x01\x03env\x01" + imported + b"\0\0" +
            b"\x07\x05\x01\x01" + export + b"\0\0")


class WasmNameTests(unittest.TestCase):
    def compare(self, a, b):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "left.wasm").write_bytes(a)
            (root / "right.wasm").write_bytes(b)
            return subprocess.run(
                [sys.executable, TOOL, "left.wasm", "right.wasm"], cwd=root,
                capture_output=True, encoding="utf-8", timeout=15,
            )

    def test_requires_the_complete_v1_header(self):
        for left, right in (
            (HEADER, HEADER[:4]),
            (HEADER, HEADER[:7]),
            (module(), b"\0asm\x02\0\0\0" + module()[8:]),
        ):
            with self.subTest(header=right[:8]):
                result = self.compare(left, right)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("right.wasm: expected a complete WebAssembly version 1 module header",
                              result.stderr)
                self.assertEqual(result.stdout, "")

    def test_compares_symbols_in_valid_modules(self):
        result = self.compare(module(), module())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("2 imported and exported names, the same in both", result.stdout)

        result = self.compare(module(), module(export=b"g", imported=b"h"))
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("only in left.wasm: export 'f'", result.stdout)
        self.assertIn("only in right.wasm: export 'g'", result.stdout)
        self.assertIn("only in left.wasm: import module='env' field='f'", result.stdout)
        self.assertIn("only in right.wasm: import module='env' field='h'", result.stdout)

        result = self.compare(HEADER, HEADER)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("0 imported and exported names, the same in both", result.stdout)
