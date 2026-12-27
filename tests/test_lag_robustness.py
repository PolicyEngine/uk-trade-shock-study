"""Robustness additions to the uprating-lag script, on small made-up arrays
(no microdata and no committed result is needed)."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "uk_trade_shock_study"))

import uprating_lag_reform as lag  # noqa: E402
from fig_extra import N_BOOT, SEED, deciles_of  # noqa: E402
from second_stage_energy import wmean  # noqa: E402

WORDS = ("One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight",
         "Nine", "Ten")


@pytest.fixture
def households():
    rng = np.random.default_rng(5)
    n = 900
    lag_hh = rng.gamma(2.0, 250.0, n)
    return {"src": rng.integers(100, 400, n),
            "w": rng.uniform(200.0, 3000.0, n),
            "equiv": rng.normal(30_000, 12_000, n),
            "lag_hh": lag_hh, "lag_nine_hh": lag_hh * 0.84,
            "col_hh": rng.choice([0.0, 300.0, 650.0], n),
            "synthetic": rng.random(n) < 0.1}


def _fig_extra_loop(x, w, equiv, src, n_boot, seed):
    """The bootstrap of fig_extra.py, written out as it is there."""
    rng = np.random.default_rng(seed)
    _, inverse = np.unique(src, return_inverse=True)
    members = np.split(np.argsort(inverse, kind="stable"),
                       np.cumsum(np.bincount(inverse))[:-1])
    n_src = len(members)
    out = []
    for _ in range(n_boot):
        idx = np.concatenate([members[j] for j in rng.integers(0, n_src, n_src)])
        wb = w[idx]
        db = deciles_of(equiv[idx], wb)
        out.append([wmean(x[idx][db == d], wb[db == d]) for d in range(10)]
                   + [wmean(x[idx], wb)])
    return np.array(out)


def test_fast_bootstrap_equals_the_energy_bootstrap(households):
    h = households
    net = np.column_stack([h["col_hh"] - h["lag_hh"],
                           h["col_hh"] - h["lag_nine_hh"]])
    fast = lag.bootstrap_decile_means(net, h["w"], h["equiv"], h["src"], 25)
    assert fast.shape == (25, 11, 2)
    for j in range(2):
        slow = _fig_extra_loop(net[:, j], h["w"], h["equiv"], h["src"], 25, SEED)
        np.testing.assert_allclose(fast[:, :, j], slow, rtol=1e-9)


def test_bootstrap_rejects_misaligned_ids(households):
    h = households
    with pytest.raises(RuntimeError, match="align"):
        lag.bootstrap_decile_means(h["lag_hh"][:, None], h["w"], h["equiv"],
                                   h["src"][:-1], 2)


def test_exclude_synthetic_weights(households):
    w, syn = households["w"], households["synthetic"]
    kept = lag.exclude_synthetic_weights(w, syn)
    assert kept.sum() == pytest.approx(w.sum())
    assert (kept[syn] == 0).all()
    assert np.ptp(kept[~syn] / w[~syn]) < 1e-12
    with pytest.raises(RuntimeError, match="align"):
        lag.exclude_synthetic_weights(w, syn[:-1])


def test_reform_uses_the_2022_value_and_the_factor():
    period = "2022-01-01.2022-12-31"
    r = lag.build_reform({"gov.dwp.x": {"value_2022": 100.0,
                                        "counterfactual_2022": 999.0}},
                         2.0, lag.FACTOR_NINE)
    assert lag.FACTOR_NINE == pytest.approx(1.090 / 1.031)
    assert r["gov.dwp.x"][period] == pytest.approx(100 * 1.090 / 1.031)
    assert r[lag.SEPTEMBER_CPI_INDEX][period] == pytest.approx(2 * 1.090 / 1.031)


def test_robustness_block(households):
    h = households
    r = lag.robustness(**h, n_boot=200)
    nine, boot = r["april_2022_cpi_variant"], r["col_minus_lag_bootstrap"]
    dec = deciles_of(h["equiv"], h["w"])
    net_nine = h["col_hh"] - h["lag_nine_hh"]
    for d, row in enumerate(nine["by_decile"]):
        m = dec == d
        assert row["col_minus_lag_gbp_per_household"] == pytest.approx(
            wmean(net_nine[m], h["w"][m]), abs=0.051)
    assert nine["lag_cost_gbp_bn"] == pytest.approx(
        float((h["lag_nine_hh"] * h["w"]).sum()) / 1e9, abs=0.006)
    a = boot["april_2022_cpi_variant"]["all_households"]
    assert (a["col_minus_lag_lo_gbp_per_household"]
            < nine["all_households"]["col_minus_lag_gbp_per_household"]
            < a["col_minus_lag_hi_gbp_per_household"])

    # Dropping the synthetic records by zero weight equals removing them.
    keep = ~h["synthetic"]
    e, w = h["equiv"][keep], h["w"][keep]
    net, dec = (h["col_hh"] - h["lag_hh"])[keep], deciles_of(e, w)
    for d, row in enumerate(r["exclude_synthetic"]["by_decile"]):
        assert row["col_minus_lag_gbp_per_household"] == pytest.approx(
            wmean(net[dec == d], w[dec == d]), abs=0.051)

    assert N_BOOT == 999 and SEED == 0


@pytest.mark.parametrize("with_robustness", [True, False])
def test_emit_from_json_alone(households, tmp_path, monkeypatch, with_robustness):
    results, paper = tmp_path / "results", tmp_path / "paper"
    results.mkdir()
    paper.mkdir()
    monkeypatch.setattr(lag, "RESULTS_DIR", results)
    monkeypatch.setattr(lag, "PAPER_DIR", paper)
    row = {k: -1.0 for k in (
        "lag_gbp_per_household", "lag_with_reported_add_on_gbp_per_household",
        "lag_pct_of_energy_shock", "col_payments_gbp_per_household",
        "col_minus_lag_gbp_per_household", "lag_gbp_bn")}
    res = {k: 1.0 for k in (
        "lag_cost_gbp_bn", "lag_cost_pct_of_base", "benefit_base_gbp_bn",
        "state_pension_gbp_bn", "non_state_pension_gbp_bn",
        "pensioner_benefits_gbp_bn", "working_age_and_other_gbp_bn",
        "household_net_income_change_gbp_bn", "parameters_changed",
        "parameter_factor")}
    res["by_benefit"] = {k: {"change_gbp_bn": 1.0} for k in lag.UPRATED_CASH}
    res["reported_amount_add_on"] = {k: 1.0 for k in (
        "total_gbp_bn", "lag_cost_with_add_on_gbp_bn",
        "state_pension_with_add_on_gbp_bn",
        "non_state_pension_with_add_on_gbp_bn")}
    res["by_decile"] = [{"decile": d, **row} for d in range(1, 11)]
    res["all_households"] = {"decile": "all", **row}
    if with_robustness:
        res["robustness"] = lag.robustness(**households, n_boot=20)
    (results / "uprating_lag_reform.json").write_text(json.dumps(res))
    lag.emit()

    text = (paper / "generated_lagreform.tex").read_text()
    lines = [x for x in text.splitlines() if x.startswith("\\newcommand")]
    names = re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{[^}]+\}$", text, re.M)
    assert len(names) == len(lines) == len(set(names))
    new = {f"SsLagDec{x}Net{e}" for x in WORDS + ("All",) for e in ("Lo", "Hi")}
    new |= {f"SsLagNine{x}{q}" for x in WORDS + ("All",)
            for q in ("Gbp", "NetGbp", "NetLo", "NetHi")}
    new |= {f"SsLagNoSyn{x}NetGbp" for x in WORDS + ("All",)}
    new |= {"SsLagDecIntervalNegativeCount", "SsLagNineIntervalNegativeCount",
            "SsLagNineNetNegativeCount", "SsLagNineBn",
            "SsLagNoSynNetNegativeCount", "SsLagNoSynBn"}
    assert new <= set(names) if with_robustness else not new & set(names)
