"""Jar extraction must stay inside the scratch folder.

`tools/datapack_upgrade_rosetta.py` promises that 'Nothing is written outside
a temporary folder'. A crafted or corrupted member named with ``..``, an
absolute path or Windows-style backslashes must be rejected rather than
clobbering files beside the scratch directory, while ordinary jar members are
still extracted unchanged.
"""
import contextlib
import importlib.util
import io
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1] / "tools"
_spec = importlib.util.spec_from_file_location(
    "datapack_upgrade_rosetta", TOOLS / "datapack_upgrade_rosetta.py")
rosetta = importlib.util.module_from_spec(_spec)
_original_path = sys.path[:]
try:
    _spec.loader.exec_module(rosetta)
finally:
    # The tool inserts tools/ at sys.path[0] at import time; discovery must not inherit that.
    sys.path[:] = _original_path

LEGIT = "data/minecraft/worldgen/noise/legit.json"
TRAVERSAL = "data/minecraft/worldgen/../../../../ESCAPED.json"


def _jar(folder, members):
    jar = folder / "in.jar"
    with zipfile.ZipFile(jar, "w") as z:
        for name, payload in members:
            z.writestr(name, payload)
    return jar


class ExtractSafetyTest(unittest.TestCase):
    def test_traversal_member_does_not_write_outside_out(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            jar = _jar(base, [(TRAVERSAL, '{"pwned":true}'), (LEGIT, '{"ok":true}')])
            out = base / "out"
            out.mkdir()
            escaped = base / "ESCAPED.json"
            escaped.write_text('{"safe":"original"}')

            rosetta.extract(jar, out)

            self.assertEqual(escaped.read_text(), '{"safe":"original"}')
            self.assertEqual(
                sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()),
                [LEGIT],
            )
            self.assertEqual((out / LEGIT).read_text(), '{"ok":true}')

    def test_normal_extraction_is_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            names = [
                LEGIT,
                "data/minecraft/worldgen/noise/other.json",
                "data/minecraft/dimension_type/overworld.json",
            ]
            jar = _jar(base, [(n, '{"n":%d}' % i) for i, n in enumerate(names)])
            out = base / "out"
            out.mkdir()

            rosetta.extract(jar, out)

            for i, n in enumerate(names):
                self.assertEqual((out / n).read_text(), '{"n":%d}' % i)
            self.assertEqual(
                sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()),
                sorted(names),
            )

    def test_backslash_traversal_member_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            backslash = "data/minecraft/worldgen/..\\..\\..\\..\\ESCAPED_BS.json"
            jar = _jar(base, [(backslash, '{"pwned":true}'), (LEGIT, '{"ok":true}')])
            out = base / "out"
            out.mkdir()

            rosetta.extract(jar, out)

            self.assertFalse((base / "ESCAPED_BS.json").exists())
            self.assertTrue((out / LEGIT).is_file())

    def test_unsafe_names_are_rejected_by_safe_target(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            out.mkdir()
            for name in [
                "/absolute/path.json",
                "C:\\worldgen\\evil.json",
                "data/minecraft/worldgen/../../../../etc.json",
                "data/minecraft/worldgen/..\\..\\..\\..\\etc.json",
            ]:
                self.assertIsNone(rosetta._safe_target(out, name), name)
            self.assertIsNotNone(rosetta._safe_target(out, LEGIT))


class RegistryCoverageTest(unittest.TestCase):
    def test_reports_only_shared_records_omitted_from_the_upgrade(self):
        prefix = "data/minecraft/worldgen/"
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            game = base / "game"
            jars = game / "jars"
            jars.mkdir(parents=True)
            source = _jar(base, [(prefix + name, "{}") for name in (
                "configured_carver/cave.json", "configured_carver/canyon.json",
                "configured_carver/removed_kept.json", "configured_carver/removed_dropped.json",
                "configured_feature/overworld/missing.json", "noise/missing.json",
            )])
            _jar(jars, [(prefix + name, "{}") for name in (
                "carver/cave.json", "carver/canyon.json", "carver/target_only.json",
                "feature/overworld/missing.json", "noise/missing.json",
            )]).rename(jars / "server-game.jar")
            converter = base / "convert.py"
            converter.write_text(
                "from pathlib import Path\n"
                "import sys\n"
                "source, out = map(Path, sys.argv[1:])\n"
                "root = Path('data/minecraft/worldgen')\n"
                "for name in ('cave.json', 'removed_kept.json'):\n"
                "    target = out / root / 'carver' / name\n"
                "    target.parent.mkdir(parents=True, exist_ok=True)\n"
                "    target.write_bytes((source / root / 'configured_carver' / name).read_bytes())\n",
                encoding="utf-8",
            )
            run = subprocess.run

            def fixture(command, **kwargs):
                if command[0] == "cargo":
                    return subprocess.CompletedProcess(command, 0)
                self.assertEqual(command[1], "upgrade-datapack")
                return run([sys.executable, converter, *command[2:]], **kwargs)

            def compare(*selection):
                argv = ["datapack_upgrade_rosetta.py", "--jar-26-2", str(source), *selection]
                with mock.patch.object(rosetta.lab, "GAME", game), \
                        mock.patch.object(rosetta.lab, "cargo_target", return_value=base / "target"), \
                        mock.patch.object(rosetta.subprocess, "run", side_effect=fixture), \
                        mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertIsNone(rosetta.main())
                return out.getvalue()

            report = compare()
            rows = {line.split()[0]: line.split()[1:] for line in report.splitlines()
                    if line.startswith("worldgen/")}
            self.assertEqual(rows["worldgen/carver"], ["1", "0", "1", "1"])
            self.assertEqual(rows["worldgen/feature"], ["0", "0", "0", "1"])
            self.assertEqual(rows["worldgen/noise"], ["0", "0", "0", "1"])
            for name in ("carver/canyon.json", "feature/overworld/missing.json", "noise/missing.json"):
                self.assertIn("missing from upgrade: " + prefix + name, report)
            for name in ("target_only.json", "removed_dropped.json"):
                self.assertNotIn(name, report)

            filtered = compare("--registry", "worldgen/carver")
            self.assertIn("carver/canyon.json", filtered)
            self.assertNotIn("worldgen/feature", filtered)
            self.assertNotIn("worldgen/noise", filtered)


if __name__ == "__main__":
    unittest.main()
