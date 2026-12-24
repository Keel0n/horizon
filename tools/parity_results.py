#!/usr/bin/env python3
"""What one runner of hosted parity (.github/workflows/parity-hosted.yml) reports of its tools/parity.py run.

    python3 tools/parity_results.py SHARD KEPT STARTED HARNESS...

Into the folder KEPT, which the workflow uploads: the first run's log of each retried harness, the last log of each that
did not pass, and results-SHARD.json: {harness: {"status", "retried", "rerun"}} from the records finished since the file
STARTED was made. The restored parity state holds main's earlier results. A harness with no record from this run is left
out, so the verdict says it did not finish, never that it passed.

"rerun" is null for a harness that wasn't run again, else how `tools/parity_main.py verdict` saw it end ("pass" or
"fail"), from this attempt's report (PARITY_RUN_ID). "status" is then that end too: parity-main's rule, by which a
failure that passes when run again at the same commit is a flake.
"""
import json
import os
from pathlib import Path
import shutil
import sys
import time

RUNNER = Path(".local/parity-runner")


def read(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def reruns():
    """{harness: its last result} of this attempt's verdict report; none where the report is missing."""
    harnesses = read(RUNNER / f"verdict-{os.environ.get('PARITY_RUN_ID') or 'none'}.json").get("harnesses")
    ended = {}
    for name, tries in (harnesses if isinstance(harnesses, dict) else {}).items():
        again = [entry for entry in tries if str(entry.get("try", "")).startswith("rerun at HEAD")]
        if again:
            ended[name] = "pass" if again[-1].get("result") == "pass" else "fail"
    return ended


def report(shard, kept, started, names):
    kept.mkdir(parents=True, exist_ok=True)
    records, again, results = read(RUNNER / "state.json").get("harnesses") or {}, reruns(), {}
    try:
        # tools/parity.py's own format and clock for a record's `finished`.
        since = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started.stat().st_mtime))
    except OSError:
        since = None  # the harnesses never started: nothing here is this run's
    for name in names:
        record = records.get(name)
        if since and isinstance(record, dict) and str(record.get("finished", "")) >= since:
            passed = again.get(name, record.get("status")) == "pass" and record.get("status") == "pass"
            results[name] = {"status": "pass" if passed else "fail", "retried": bool(record.get("retried")),
                             "rerun": again.get(name)}
        # The batch's log of a harness that ran again was moved aside first (the workflow's rerun step).
        batch, live = RUNNER / "batch-logs", RUNNER / "logs"
        first_name = f"{name}.first-run.log"
        latest_first = live / first_name
        # Both the batch and the verdict can retry the same harness.
        batch_first_name = f"{name}.batch.first-run.log" if latest_first.exists() else first_name
        logs = [
            (batch / first_name, batch_first_name),
            (batch / f"{name}.log", f"{name}.batch.log"),
            (latest_first, first_name),
        ]
        if results.get(name, {}).get("status") != "pass":
            logs.append((live / f"{name}.log", f"{name}.log"))
        for log, artifact_name in logs:
            if log.exists():
                shutil.copy(log, kept / artifact_name)
    (kept / f"results-{shard}.json").write_text(json.dumps(results), encoding="utf-8")


if __name__ == "__main__":
    report(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
