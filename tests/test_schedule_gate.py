"""Scheduled runs are a fallback: skipped when late or already covered by a direct run."""
import os
import re
import sys
from datetime import datetime, timezone

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".github", "workflows"))
import schedule_gate as sg  # noqa: E402

SLOTS = {"0 15 * * 1-5": "open", "15 16 * * 1-5": "preclose", "20 21 * * 1-5": "close"}


def _now(h, m, day=8):
    return datetime(2026, 12, day, h, m, tzinfo=timezone.utc)


def _run(mode, created, conclusion="success"):
    return {"displayTitle": f"Signal Monitor ({mode})", "createdAt": created, "conclusion": conclusion}


def test_direct_run_keeps_its_own_mode():
    assert sg.decide("workflow_dispatch", "", "preclose", SLOTS, _now(3, 0), []) == ("preclose", False, "started directly")


def test_scheduled_run_takes_mode_from_its_cron_line_not_the_clock():
    # the open slot starting three hours late is still the open run
    mode, skip, _ = sg.decide("schedule", "0 15 * * 1-5", "", SLOTS, _now(18, 0), [])
    assert (mode, skip) == ("open", False)


def test_scheduled_run_is_skipped_when_a_direct_run_covered_the_slot():
    runs = [_run("open", "2026-12-08T14:45:03Z")]
    assert sg.decide("schedule", "0 15 * * 1-5", "", SLOTS, _now(15, 2), runs)[1] is True
    # a run still in progress counts; another mode, a failed run or yesterday's run does not
    assert sg.decide("schedule", "0 15 * * 1-5", "", SLOTS, _now(15, 2), [_run("open", "2026-12-08T14:59:00Z", "")])[1] is True
    assert sg.decide("schedule", "0 15 * * 1-5", "", SLOTS, _now(15, 2), [_run("close", "2026-12-08T14:45:03Z")])[1] is False
    assert sg.decide("schedule", "0 15 * * 1-5", "", SLOTS, _now(15, 2), [_run("open", "2026-12-08T14:45:03Z", "failure")])[1] is False
    assert sg.decide("schedule", "0 15 * * 1-5", "", SLOTS, _now(15, 2), [_run("open", "2026-12-07T14:45:03Z")])[1] is False


def test_scheduled_run_is_skipped_when_it_starts_too_late():
    # Monday's close slot (21:20 UTC) arriving Tuesday 06:40 UTC, as on 2026-12-08
    mode, skip, reason = sg.decide("schedule", "20 21 * * 1-5", "", SLOTS, _now(6, 40), [])
    assert (mode, skip) == ("close", True) and "late" in reason
    assert sg.decide("schedule", "20 21 * * 1-5", "", SLOTS, _now(1, 20, day=9), [])[1] is False   # exactly 4 h
    assert sg.decide("schedule", "20 21 * * 1-5", "", SLOTS, _now(1, 21, day=9), [])[1] is True


def test_unknown_schedule_line_fails_loudly():
    with pytest.raises(SystemExit):
        sg.decide("schedule", "5 5 * * *", "", SLOTS, _now(5, 5), [])


def test_main_writes_outputs(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("INPUT_MODE", "open")
    sg.main(["--workflow", "signal_monitor.yml", "--slot", "0 15 * * 1-5=open"])
    assert out.read_text() == "mode=open\nskip=false\n"


@pytest.mark.parametrize("wf", ["signal_monitor.yml", "move_19b_tracker.yml"])
def test_every_cron_line_in_the_workflow_has_a_slot(wf):
    text = open(os.path.join(ROOT, ".github", "workflows", wf)).read()
    crons = re.findall(r"- cron: '([^']+)'", text)
    slots = dict(s.rsplit("=", 1) for s in re.findall(r'--slot "([^"]+)"', text))
    assert crons and set(crons) == set(slots)
    assert "run-name:" in text and "actions: read" in text
