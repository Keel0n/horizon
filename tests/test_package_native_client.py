"""Portable native archives contain the selected executable bytes."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLIENT = b"synthetic client bytes"
CTL = b"synthetic control bytes"


@unittest.skipUnless(sys.platform.startswith("linux") or sys.platform == "darwin",
                     "native packaging supports Linux and macOS")
class NativeClientPackageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        tools = self.root / "tools"
        tools.mkdir()
        for name in ("package_native_client.py", "lab.py"):
            shutil.copyfile(ROOT / "tools" / name, tools / name)
        shutil.copyfile(ROOT / "research-lock.json", self.root / "research-lock.json")
        for relative in ("LICENSE", "LICENSES/GPL.txt", "THIRD_PARTY_NOTICES.md",
                         "docs/media/icon-256.png"):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic fixture")
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                        "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
                        "commit", "-q", "--allow-empty", "-m", "fixture"], cwd=self.root, check=True)
        self.resources = self.root / "resources"
        (self.resources / "assets/minecraft").mkdir(parents=True)
        (self.resources / "horizon-resources.json").write_text("{}")
        (self.resources / "assets/minecraft/sounds.json").write_text("{}")

    def binaries(self, folder, companion=True):
        folder.mkdir()
        for name, payload in (("horizon-client", CLIENT), ("horizon-ctl", CTL)):
            if name == "horizon-ctl" and not companion:
                continue
            path = folder / name
            path.write_bytes(payload)
            path.chmod(0o755)

    def package(self, binary, name="out"):
        out = self.root / name
        completed = subprocess.run(
            [sys.executable, str(self.root / "tools/package_native_client.py"),
             "--binary", str(binary), "--resources", str(self.resources), "--out", str(out)],
            capture_output=True, text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        archive, = out.glob("*.tar.gz")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        self.assertEqual((out / (archive.name + ".sha256")).read_text(),
                         f"{digest}  {archive.name}\n")
        return archive

    def assert_binary(self, tar, name, payload):
        member = tar.getmember("horizon/" + name)
        self.assertTrue(member.isfile(), f"{name} must be a regular file, got type={member.type!r} link={member.linkname!r}")
        self.assertEqual(tar.extractfile(member).read(), payload)
        self.assertTrue(member.mode & 0o111)

    def test_regular_executables(self):
        folder = self.root / "build"
        self.binaries(folder)
        with tarfile.open(self.package(folder / "horizon-client")) as tar:
            self.assert_binary(tar, "horizon-client", CLIENT)
            self.assert_binary(tar, "horizon-ctl", CTL)

    def test_linked_executables_are_packaged_as_files(self):
        real = self.root / "actual-build"
        self.binaries(real)
        # Keep the optional companion beside the selected link, not at its
        # resolved parent. The two locations deliberately carry different bytes.
        (real / "horizon-ctl").write_bytes(b"wrong companion")
        ctl_dir = self.root / "ctl-build"
        ctl_dir.mkdir()
        ctl = ctl_dir / "horizon-ctl"
        ctl.write_bytes(CTL)
        ctl.chmod(0o755)
        for style in ("absolute", "relative"):
            with self.subTest(style=style):
                links = self.root / style
                links.mkdir()
                for name, target in (("horizon-client", real / "horizon-client"),
                                     ("horizon-ctl", ctl)):
                    (links / name).symlink_to(target if style == "absolute" else
                                               Path("..") / target.parent.name / name)
                with tarfile.open(self.package(links / "horizon-client", style + "-out")) as tar:
                    for name, payload in (("horizon-client", CLIENT), ("horizon-ctl", CTL)):
                        with self.subTest(binary=name):
                            self.assert_binary(tar, name, payload)

    def test_missing_optional_companion(self):
        real = self.root / "actual-build"
        self.binaries(real)
        links = self.root / "links"
        links.mkdir()
        (links / "horizon-client").symlink_to(real / "horizon-client")
        with tarfile.open(self.package(links / "horizon-client")) as tar:
            self.assertNotIn("horizon/horizon-ctl", tar.getnames())

    def test_resources_keep_existing_symlink_policy(self):
        folder = self.root / "build"
        self.binaries(folder)
        path = self.resources / "manifest-link.json"
        path.symlink_to("horizon-resources.json")
        with tarfile.open(self.package(folder / "horizon-client")) as tar:
            member = tar.getmember("horizon/resources/manifest-link.json")
            self.assertTrue(member.issym())
            self.assertEqual(member.linkname, "horizon-resources.json")


if __name__ == "__main__":
    unittest.main()
