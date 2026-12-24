"""Tests for vanilla-map references and recorded harness coverage."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from tools import parity_harness_settings, vanilla_map as vm


class CommentTextTest(unittest.TestCase):
    def test_slashes_in_a_string_are_not_a_comment(self):
        line = 'let url = "https://example.invalid//path"; // real comment'
        self.assertEqual(vm.comment_text(line), "// real comment")

    def test_slashes_in_a_raw_string_are_not_a_comment(self):
        line = 'let url = r#"http://net.minecraft.example/FooBar"#; // real comment'
        self.assertEqual(vm.comment_text(line), "// real comment")

    def test_escaped_quote_does_not_end_the_string(self):
        line = r'let s = "a\"//not-a-comment"; // real comment'
        self.assertEqual(vm.comment_text(line), "// real comment")

    def test_char_literal_slashes_are_not_a_comment(self):
        line = "let c = '/'; // real comment"
        self.assertEqual(vm.comment_text(line), "// real comment")

    def test_no_comment_returns_empty(self):
        self.assertEqual(vm.comment_text('let url = "https://example.invalid//path";'), "")

    def test_rust_references_ignores_a_class_inside_a_url_string(self):
        names = vm.Names(["net/minecraft/example/FooBar"])
        lines = 'let url = "http://net.minecraft.example/FooBar"; // plain comment\n'
        refs = vm.rust_references(["example.rs"], names, read=lambda f: lines)
        self.assertEqual(refs, {})


class RecordedDependenciesTest(unittest.TestCase):
    def test_dependency_lists_are_deduplicated_and_keep_empty_records(self):
        with tempfile.TemporaryDirectory() as directory:
            shared = Path(directory)
            tools = shared / "tools"
            tools.mkdir()
            (tools / "test_demo_parity.py").write_text("PARITY_SHARDS = 7\n", encoding="utf-8")
            (tools / "test_empty_parity.py").write_text("", encoding="utf-8")
            self.assertEqual(vm.recorded_dependencies(shared, shared), {})
            dependencies = shared / "dependencies"
            dependencies.mkdir()
            for name, payload in (
                ("demo#1", '{"dependencies": ["b.java", "a.java"]}'),
                ("demo#2", '{"dependencies": ["a.java", "c.java"]}'),
                ("demo#3", '{"dependencies": []}'),
                ("demo#4", '{"dependencies": '),
                ("demo#5", '{}'),
                ("demo#6", '{"dependencies": "invalid"}'),
                ("demo#7", '{"dependencies": ["also_invalid.java", null]}'),
                ("empty", '{"dependencies": []}'),
                ("removed", '{"dependencies": ["not_a_current_harness.java"]}'),
            ):
                (dependencies / f"{name}.json").write_text(payload, encoding="utf-8")

            self.assertEqual(vm.recorded_dependencies(shared, shared), {
                "demo": ["a.java", "b.java", "c.java"],
                "empty": [],
            })

    def test_cli_maps_only_oracles_from_the_current_shard_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            tool = root / "tools" / "vanilla_map.py"
            tool.parent.mkdir()
            shutil.copyfile(vm.__file__, tool)
            settings = Path(parity_harness_settings.__file__)
            shutil.copyfile(settings, tool.with_name(settings.name))
            harness = tool.with_name("test_synthetic_parity.py")
            harness.write_text("", encoding="utf-8")

            oracle_folder = Path(vm.ORACLES)
            (root / oracle_folder).mkdir(parents=True)
            shared = root / ".local" / "parity-shared" / "dependencies"
            shared.mkdir(parents=True)
            classes = {}
            for record, (oracle, name) in (
                ("synthetic", ("ProbeBare", "BareLink")),
                ("synthetic#1", ("ProbeAlpha", "FirstLink")),
                ("synthetic#2", ("ProbeBeta", "SecondLink")),
                ("synthetic#3", ("ProbeGamma", "ThirdLink")),
            ):
                relative = oracle_folder / f"{oracle}.java"
                (root / relative).write_text(f"import net.minecraft.synthetic.{name};\n", encoding="utf-8")
                (shared / f"{record}.json").write_text(
                    json.dumps({"dependencies": [relative.as_posix()]}), encoding="utf-8",
                )
                classes[f"net/minecraft/synthetic/{name}"] = {}

            subprocess.run(["git", "add", "--", harness.relative_to(root).as_posix(), oracle_folder.as_posix()],
                           cwd=root, check=True)
            index = root / "classes.json"
            index.write_text(json.dumps(classes), encoding="utf-8")
            recorded = {p.name: p.read_bytes() for p in shared.glob("*.json")}
            for count, oracles, covered in (
                (3, ["ProbeAlpha", "ProbeBeta", "ProbeGamma"], ["FirstLink", "SecondLink", "ThirdLink"]),
                (2, ["ProbeAlpha", "ProbeBeta"], ["FirstLink", "SecondLink"]),
                (None, ["ProbeBare"], ["BareLink"]),
                (2, ["ProbeAlpha", "ProbeBeta"], ["FirstLink", "SecondLink"]),
            ):
                with self.subTest(count=count):
                    source = f"PARITY_SHARDS = ({count})\n" if count is not None else ""
                    source += "def ignored():\n    PARITY_SHARDS = 99\n"
                    harness.write_text(source, encoding="utf-8")
                    result = subprocess.run(
                        [sys.executable, str(tool), str(index), "--all"],
                        cwd=root, capture_output=True, encoding="utf-8", timeout=15,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    mapping = json.loads(result.stdout)
                    self.assertEqual(mapping["harnesses"]["synthetic"]["oracles"], oracles)
                    self.assertEqual(mapping["classes"], {
                        f"net/minecraft/synthetic/{name}": {"rust": {}, "harnesses": ["synthetic"]}
                        for name in covered
                    })
            self.assertEqual({p.name: p.read_bytes() for p in shared.glob("*.json")}, recorded)


if __name__ == "__main__":
    unittest.main()
