"""Group 16 "BEWARE of 2008": QQQ and XLP both below their 200-day average."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".github", "workflows"))
sys.path.insert(0, ROOT)
import signal_monitor_complete as mon  # noqa: E402


def _df(path):
    idx = pd.bdate_range("2025-01-01", periods=len(path))
    return pd.DataFrame({"Close": np.asarray(path, dtype=float)}, index=idx)


FLAT = [100.0] * 260
DROP3 = [100.0] * 257 + [95.0, 94.0, 93.0]          # below the 200-day for the last 3 sessions
DROP1 = [100.0] * 259 + [95.0]


def test_fires_when_both_are_below_and_counts_the_days_both_held():
    bw = mon.beware_2008({"QQQ": _df(DROP3), "XLP": _df(DROP1)})
    assert bw["fired"] and bw["days"] == 1
    assert bw["qqq"]["price"] == 93.0 and bw["qqq"]["pct"] < 0 and bw["xlp"]["pct"] < 0
    assert mon.beware_2008({"QQQ": _df(DROP3), "XLP": _df(DROP3)})["days"] == 3


def test_quiet_when_only_one_is_below_or_history_is_short():
    one = mon.beware_2008({"QQQ": _df(DROP3), "XLP": _df(FLAT[:-1] + [101.0])})
    assert one["fired"] is False and one["days"] == 0
    assert mon.beware_2008({"QQQ": _df(DROP3), "XLP": _df(DROP3[-150:])}) is None
    assert mon.beware_2008({"QQQ": _df(DROP3)}) is None


def test_message_names_the_action_the_evidence_and_its_limits():
    bw = mon.beware_2008({"QQQ": _df(DROP3), "XLP": _df(DROP3)})
    msg = mon.beware_2008_message(bw)
    assert "D- QLD" in msg and "cash (BIL)" in msg and "day 3" in msg
    assert "2008-09" in msg and "not validated" in msg and "Provisional" not in msg
    assert "Provisional" in mon.beware_2008_message(bw, provisional=True)


def test_check_signals_raises_it_as_a_warning_only(monkeypatch):
    monkeypatch.setattr(mon, "ibs_group14", lambda d, i: ([], {}))
    monkeypatch.setattr(mon, "merged_triggers_group15", lambda d, i: ([], {}))
    alerts, status = mon.check_signals({"QQQ": _df(DROP3), "XLP": _df(DROP3)})
    hit = [a for a in alerts if "BEWARE of 2008" in a[0]]
    assert len(hit) == 1 and hit[0][2] == "warning" and status["beware_2008"]["fired"]
    alerts, status = mon.check_signals({"QQQ": _df(DROP3), "XLP": _df(FLAT)})
    assert not [a for a in alerts if "BEWARE" in a[0]] and status["beware_2008"]["fired"] is False
