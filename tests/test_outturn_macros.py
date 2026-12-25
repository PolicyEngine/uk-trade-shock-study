"""The Guarantee against its 2022-23 cost, on the committed results."""

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "uk_trade_shock_study"))

import second_stage_energy as stage  # noqa: E402

RES = json.loads((REPO / "results" / "second_stage_energy.json").read_text())


def test_scale_of_one_returns_the_headline_rates():
    r = stage.scaled_quantity_rates(RES, 1.0)
    d = RES["discretionary"]
    assert r["full"] == pytest.approx(d["rate_pct_of_counterfactual"], abs=0.1)
    assert r["energy_specific"] == pytest.approx(d["energy_specific_rate_pct"], abs=0.1)
    assert r["deciles"][0] == pytest.approx(RES["by_decile"][0]["cushioning_rate_pct"])


def test_matched_guarantee_equals_the_outturn_and_raises_the_rates():
    m = stage.outturn_macros(RES)
    factor = float(m["OutturnRebase"]) / RES["meta"]["energy_rebase_factor"]
    epg = RES["discretionary"]["epg_gbp_bn"]
    assert epg * factor == pytest.approx(stage.P["epg_outturn_gbp_bn"], rel=0.01)
    assert (RES["discretionary"]["rate_pct_of_counterfactual"]
            < float(m["DemandFullRatePct"]) < float(m["OutturnFullRatePct"]))


def test_headline_lies_between_the_price_and_quantity_readings_of_the_gap():
    m, d = stage.outturn_macros(RES), RES["discretionary"]
    for key, head in (("Full", "rate_pct_of_counterfactual"),
                      ("EnergySpecific", "energy_specific_rate_pct")):
        assert float(m[f"OutturnPrice{key}RatePct"]) < d[head] < float(m[f"Outturn{key}RatePct"])
