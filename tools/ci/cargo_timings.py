"""Print the slowest compile units of a Cargo `--timings` report, so CI shows what bounds a build.

    python3 tools/ci/cargo_timings.py target/cargo-timings/cargo-timing.html [--top 25]
"""
import argparse
import json
import re
import sys
from pathlib import Path


def units(html: str) -> list[dict]:
    """The report's unit list: Cargo embeds it as `const UNIT_DATA = [...];`."""
    match = re.search(r"const UNIT_DATA = (\[.*?\]);", html, re.S)
    if match is None:
        raise ValueError("no UNIT_DATA in the Cargo timings report")
    return json.loads(match.group(1))


def summary(data: list[dict], top: int) -> list[str]:
    """Summarize a single Cargo timing report."""
    return _summary_for_reports([data], top)


def _summary_for_reports(reports: list[list[dict]], top: int) -> list[str]:
    if top < 0:
        raise ValueError("--top must be non-negative")
    # Each sequential Cargo invocation starts its own clock, and its units may run in parallel.
    wall = sum(max((unit["start"] + unit["duration"] for unit in report), default=0.0)
               for report in reports)
    data = [unit for report in reports for unit in report]
    lines = [f"units={len(data)} wall={wall:.1f}s summed={sum(unit['duration'] for unit in data):.1f}s"]
    for unit in sorted(data, key=lambda unit: unit["duration"], reverse=True)[:top]:
        target = unit["target"].strip() or "lib"
        lines.append(f"{unit['duration']:8.1f}s start={unit['start']:7.1f}s {unit['name']} {target} ({unit['mode']})")
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="+", type=Path,
                        help="one or more timing reports from sequential Cargo invocations")
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args()
    if args.top < 0:
        parser.error("--top must be non-negative")
    reports = [units(report.read_text(encoding="utf-8")) for report in args.report]
    sys.stdout.reconfigure(errors="backslashreplace")
    print("\n".join(_summary_for_reports(reports, args.top)))
