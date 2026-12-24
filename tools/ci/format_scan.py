#!/usr/bin/env python3
"""The repository's formatting scan used by `tools/pr_ready.py`.

    python3 tools/ci/format_scan.py

`cargo fmt --all` reaches only the modules a `mod` line names, so it misses the gameplay modules the build derives
(`.game-area`), the API and vocabulary files a build script includes, and the generator's and wire loopback's
fixtures. Each of those is checked by path as well. Every check runs, so one run names every unformatted file; the
exit status is 1 if any of them failed. On Windows, Cargo targets are checked one workspace package at a time.
Path batches over the Windows rustfmt command-line budget fail before launch while the other checks run.
The launcher is a separate workspace with its own check.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Every `.rs` file under these folders, checked one file at a time (no child modules followed).
TREES = ("crates/horizon-mod-api/src", "crates/horizon-mod-vocab/src", "crates/horizon-client/src/game")
# Files no `mod` line reaches.
DISCOVERED = ("crates/horizon-mod-api-gen/dispatch-tests/src/fixtures/*.rs",
              "crates/horizon-mod-api-gen/dispatch-tests/src/fixtures/*/*.rs",
              "crates/horizon-mod-wasm/wire-loopback/tests/wire_loopback/*.rs")
RUSTFMT = ["rustfmt", "--edition", "2024", "--check", "--config", "skip_children=true"]
CHUNK = 200
# Leave room below CreateProcessW's 32,767-unit limit for rustfmt wrappers.
WINDOWS_RUSTFMT_COMMAND_BUDGET = 30_000


def windows_command_units(command: list[str]) -> int:
    quoted = subprocess.list2cmdline(command)
    return len(quoted.encode("utf-16-le", errors="surrogatepass")) // 2 + 1


def commands(root: Path, *, windows: bool = False) -> list[list[str]]:
    workspace = [["cargo", "fmt", "--all", "--", "--check"]]
    if windows:
        # cargo fmt --all sends every target path to one rustfmt invocation per edition.
        # On Windows that can exceed CreateProcess's command-line limit before rustfmt starts.
        metadata = subprocess.check_output(["cargo", "metadata", "--no-deps", "--format-version", "1"],
                                           cwd=root, encoding="utf-8")
        workspace = [["cargo", "fmt", "-p", package["name"], "--", "--check"]
                     for package in json.loads(metadata)["packages"]]
    files = sorted(path.relative_to(root).as_posix() for tree in TREES for path in (root / tree).rglob("*.rs"))
    files += sorted(path.relative_to(root).as_posix() for pattern in DISCOVERED for path in root.glob(pattern))
    return workspace + [
        RUSTFMT + files[start:start + CHUNK] for start in range(0, len(files), CHUNK)]


def main() -> int:
    windows = sys.platform == "win32"
    failed = 0
    for command in commands(ROOT, windows=windows):
        if windows and command[0] == RUSTFMT[0]:
            units = windows_command_units(command)
            if units > WINDOWS_RUSTFMT_COMMAND_BUDGET:
                files = len(command) - len(RUSTFMT)
                print(f"format_scan: Windows rustfmt batch of {files} files uses {units:,} UTF-16 code units "
                      f"and exceeds the {WINDOWS_RUSTFMT_COMMAND_BUDGET:,}-unit budget.", file=sys.stderr)
                failed += 1
                continue
        if subprocess.run(command, cwd=ROOT).returncode != 0:
            failed += 1
    if failed:
        print(f"format_scan: {failed} formatting check(s) failed; the details are above.", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
