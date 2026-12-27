"""Support against energy cost household by household (household_cushion.py)."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "uk_trade_shock_study"))
from household_cushion import coverage  # noqa: E402

RES = json.loads((ROOT / "results" / "household_cushion.json").read_text())
CENTRAL = json.loads(
    (ROOT / "results" / "second_stage_energy.json").read_text())
RUNS = ["full", "energy_specific", "full_no_synthetic",
        "full_outturn_rebase", "full_no_rebase"]


def test_coverage_on_a_hand_worked_case():
    # One household covered twice over, one half covered (three times the
    # weight), one with no energy cost, which counts as covered.
    cost = np.array([100.0, 200.0, 0.0])
    support = np.array([200.0, 100.0, 50.0])
    w = np.array([1.0, 3.0, 1.0])
    r = coverage(cost, support, w, np.array([0, 1, 1]))
    assert r["all"]["under_share_pct"] == 60.0
    assert r["all"]["aggregate_rate_pct"] == round(100 * 550 / 700, 1)
    assert r["all"]["uncovered_cost_pct"] == round(100 * 300 / 700, 1)
    assert r["by_decile"][1]["p50_pct"] == 50.0
    assert r["by_decile"][2] is None


def test_decile_rates_match_the_energy_stage():
    for ours, theirs in zip(RES["full"]["by_decile"], CENTRAL["by_decile"]):
        assert abs(ours["aggregate_rate_pct"]
                   - theirs["cushioning_rate_pct"]) < 0.051
    for ours, theirs in zip(RES["energy_specific"]["by_decile"],
                            CENTRAL["by_decile"]):
        assert abs(ours["aggregate_rate_pct"]
                   - theirs["energy_specific_rate_pct"]) < 0.051


def test_accounting_bounds_hold():
    for run in RUNS:
        for r in [RES[run]["all"], *RES[run]["by_decile"]]:
            # cost less support cannot exceed the uncovered part
            assert r["uncovered_cost_pct"] >= 100 - r["aggregate_rate_pct"] - 0.11
            assert r["p10_pct"] <= r["p50_pct"] <= r["p90_pct"]
            assert 0 <= r["under_share_pct"] <= 100


def test_more_support_or_less_energy_use_covers_more_households():
    share = {k: RES[k]["all"]["under_share_pct"] for k in RUNS}
    assert share["energy_specific"] > share["full"]
    assert share["full_outturn_rebase"] < share["full"] < share["full_no_rebase"]
