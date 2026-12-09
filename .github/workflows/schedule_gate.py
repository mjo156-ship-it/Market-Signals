"""Decide whether a workflow run should go ahead, and in which mode.

The owner's Mac starts these workflows directly at the intended Eastern times
(workflow_dispatch with an explicit mode), because GitHub starts `schedule`
events hours late. The schedule stays only as a fallback, a few minutes after
each direct start. A scheduled run goes ahead only when

  * it started within MAX_LATE_MIN of its scheduled time, and
  * no directly started run of the same mode was created in the last
    LOOKBACK_HOURS (failed and cancelled ones do not count).

A scheduled run takes its mode from the cron line that fired it, never from the
clock, so a late run cannot be sent under the wrong label.

Usage (in a workflow step):
  python .github/workflows/schedule_gate.py --workflow signal_monitor.yml \
      --slot "0 15 * * 1-5=open" --slot "15 16 * * 1-5=preclose" ...
Reads EVENT_NAME, SCHEDULE and INPUT_MODE from the environment and writes
`mode` and `skip` to $GITHUB_OUTPUT.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone

MAX_LATE_MIN = 240
LOOKBACK_HOURS = 12
FAILED = {"failure", "cancelled", "timed_out", "startup_failure"}


def minutes_late(cron: str, now: datetime) -> int:
    """Minutes since the cron line's time of day, in UTC (0 to 1439)."""
    minute, hour = cron.split()[:2]
    return (now.hour * 60 + now.minute - (int(hour) * 60 + int(minute))) % 1440


def already_sent(mode: str, runs: list, now: datetime) -> bool:
    """True when a directly started run of this mode was created recently and did not fail."""
    since = now - timedelta(hours=LOOKBACK_HOURS)
    for r in runs:
        if not str(r.get("displayTitle") or "").endswith(f"({mode})"):
            continue
        if (r.get("conclusion") or "") in FAILED:
            continue
        try:
            created = datetime.fromisoformat(str(r.get("createdAt")).replace("Z", "+00:00"))
        except ValueError:
            continue
        if created >= since:
            return True
    return False


def decide(event: str, cron: str, input_mode: str, slots: dict, now: datetime, runs: list) -> tuple:
    """(mode, skip, reason) for this run."""
    if event != "schedule":
        return input_mode, False, "started directly"
    if cron not in slots:
        raise SystemExit(f"schedule_gate: no mode is set for the schedule line {cron!r}")
    mode = slots[cron]
    late = minutes_late(cron, now)
    if late > MAX_LATE_MIN:
        return mode, True, f"scheduled run started {late} minutes late (limit {MAX_LATE_MIN})"
    if already_sent(mode, runs, now):
        return mode, True, f"a directly started {mode} run already covered this slot"
    return mode, False, f"fallback: no directly started {mode} run found, {late} minutes after schedule"


def direct_runs(workflow: str) -> list:
    """Recent workflow_dispatch runs of the workflow; empty if they cannot be listed."""
    try:
        out = subprocess.run(
            ["gh", "run", "list", "--workflow", workflow, "--event", "workflow_dispatch",
             "--limit", "30", "--json", "displayTitle,conclusion,createdAt"],
            capture_output=True, text=True, timeout=60, check=True).stdout
        return json.loads(out)
    except Exception as e:  # the fallback should still send if the list is unavailable
        print(f"schedule_gate: could not list direct runs ({e}); treating as none")
        return []


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workflow", required=True)
    ap.add_argument("--slot", action="append", default=[], help='"<cron line>=<mode>"')
    a = ap.parse_args(argv)
    slots = dict(s.rsplit("=", 1) for s in a.slot)
    event = os.environ.get("EVENT_NAME", "")
    runs = direct_runs(a.workflow) if event == "schedule" else []
    mode, skip, reason = decide(event, os.environ.get("SCHEDULE", ""), os.environ.get("INPUT_MODE", ""),
                                slots, datetime.now(timezone.utc), runs)
    print(f"schedule_gate: mode={mode} skip={str(skip).lower()} ({reason})")
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        f.write(f"mode={mode}\nskip={str(skip).lower()}\n")


if __name__ == "__main__":
    main()
