"""The two alternative annualisations of the TCA food shock."""

import json
import re
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parent.parent / "results"
RES = json.loads((RESULTS / "results.json").read_text())
DERIVED = RES["derived"]
CENTRAL = RES["episodes"]["E1_tca_food"]["central"]
VARIANTS = {"tca_post_entry": (250, 27), "tca_revised": (536.54 / 1.299, 36)}


@pytest.mark.parametrize("key", VARIANTS)
def test_level_is_cumulative_over_window(key):
    cumulative, months = VARIANTS[key]
    v = DERIVED[key]
    annual = cumulative * 12 / months
    assert v["all_households_gbp_per_year"] == pytest.approx(annual, abs=0.05)
    households_m = (CENTRAL["aggregate_end_state_gbp_bn_per_year"] * 1000
                    / CENTRAL["all_households_end_state_gbp_per_year"])
    assert v["aggregate_gbp_bn_per_year"] == pytest.approx(
        annual * households_m / 1000, rel=0.005)


@pytest.mark.parametrize("key", VARIANTS)
def test_deciles_follow_the_existing_allocation(key):
    v = DERIVED[key]
    assert len(v["per_decile"]) == 10
    for row, end in zip(v["per_decile"], CENTRAL["per_decile_end_state_annual"]):
        for field, tol in (("gbp_per_year", 0.051), ("pct_of_total_spend", 0.00051)):
            assert row[field] == pytest.approx(
                end[field] * v["scale_on_end_state"], abs=tol)


def test_post_entry_is_the_headline_over_a_shorter_window():
    ratio = (DERIVED["tca_post_entry"]["aggregate_gbp_bn_per_year"]
             / DERIVED["tca_window_average"]["aggregate_gbp_bn_per_year"])
    assert ratio == pytest.approx(39 / 27, rel=0.005)


@pytest.mark.parametrize("key", VARIANTS)
def test_energy_ratio_uses_the_realised_path(key):
    v = DERIVED[key]
    energy = DERIVED["energy_realised_path"]["aggregate_gbp_bn_per_year"]
    assert v["realised_energy_to_tca_ratio"] == pytest.approx(
        energy / v["aggregate_gbp_bn_per_year"], abs=0.07)


def test_macros_are_letters_only_and_match_results():
    tex = (RESULTS / "generated_multishock.tex").read_text()
    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", tex))
    for key, tag in (("tca_post_entry", "MsTcaPostEntry"),
                     ("tca_revised", "MsTcaRevised")):
        names = [n for n in macros if n.startswith(tag)]
        assert len(names) >= 9
        assert all(n.isalpha() for n in names)
        v = DERIVED[key]
        assert macros[f"{tag}AggBn"] == f"{v['aggregate_gbp_bn_per_year']:.1f}"
        for idx, dec in ((0, "DecOne"), (9, "DecTen")):
            row = v["per_decile"][idx]
            assert macros[f"{tag}Gbp{dec}"] == f"{row['gbp_per_year']:.0f}"
            assert macros[f"{tag}PctSpend{dec}"] == f"{row['pct_of_total_spend']:.2f}"
        assert macros[f"{tag}EnergyRatio"] == f"{v['realised_energy_to_tca_ratio']:.1f}"


def test_revised_estimate_is_converted_from_dollars():
    v = DERIVED["tca_revised"]
    assert v["cumulative_per_household_usd"] == 536.54
    assert v["cumulative_per_household"] == pytest.approx(413.0, abs=0.1)
