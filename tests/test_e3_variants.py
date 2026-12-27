"""Tests for the E3 variants: the pharmaceutical exemption, the other tariff
schedules read off one set of passes, and the run without SPI-synthetic
households. A toy tax-benefit model stands in for PolicyEngine; no
microdata."""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analysis import emit_e3_macros, run_scenarios
from tariff_pipeline import expectation, runner
from tariff_pipeline.exposure import (
    BASELINE_TARIFF,
    PETROLEUM_SIC,
    PHARMA_SIC,
    TARIFF_SCENARIOS,
    load_us_export_intensity,
    sector_earnings_shocks,
    tariff_rates,
)

from uk_trade_shock_study import microcosm

PERIOD = 2026
PINS = {"model_version": "0.0.0", "certified_data_build_id": "toy"}
NET = "hbai_household_net_income"


# --------------------------------------------------------------------------
# tariff schedules
# --------------------------------------------------------------------------


def test_earlier_schedule_differs_only_in_pharma_and_petroleum():
    full, old = tariff_rates("full_tariff"), tariff_rates("full_tariff_pharma")
    exempt = [PETROLEUM_SIC, PHARMA_SIC]
    assert (full.loc[exempt] == 0.0).all()
    assert (old.loc[exempt] == BASELINE_TARIFF).all()
    pd.testing.assert_series_equal(full.drop(exempt), old.drop(exempt))


def test_widest_schedule_covers_every_other_one():
    widest = sector_earnings_shocks(run_scenarios.E3_WIDEST_SCHEDULE) > 0
    assert widest.all() and len(widest) == len(load_us_export_intensity())
    assert {*TARIFF_SCENARIOS, "measured"} == {
        "full_tariff", *run_scenarios.E3_VARIANT_SCHEDULES
    }


# --------------------------------------------------------------------------
# toy model
# --------------------------------------------------------------------------


class ToySim:
    """Household tax-benefit model: 20% income tax, and Universal Credit for
    households whose earnings fall below a floor (so two losses in one
    household interact), paid to newly entitled units only if they claim."""

    FLOOR, AWARD = 25_000.0, 9_000.0

    def __init__(self, persons, household, weight, flag=None):
        self.p, self.h, self.w = persons, household, weight
        n = weight.size
        self.earn = np.bincount(household, persons["employment_income"], n)
        self.flag = np.zeros(n, dtype=bool) if flag is None else flag

    def _household(self, name):
        n = self.w.size
        people = np.bincount(self.h, minlength=n).astype(float)
        tax = 0.2 * self.earn
        entitled = np.maximum(self.AWARD - 0.3 * self.earn, 0.0) * (self.earn < self.FLOOR)
        uc = np.where(self.flag, entitled, 0.0)
        net = self.earn - tax + uc
        known = {
            "household_id": 1000 + np.arange(n)[::-1],
            "household_weight": self.w,
            "household_count_people": people,
            "employment_income": self.earn,
            "income_tax": tax,
            "universal_credit": uc,
            NET: net,
            f"{NET}_before_reset_to_zero": net,
            "gov_balance": tax - uc,
            "equiv_hbai_household_net_income": net / people,
            "equiv_hbai_household_net_income_ahc": net / people,
            "would_claim_uc": self.flag,
            "region": np.where(np.arange(n) % 2, "WALES", "LONDON"),
        }
        return known.get(name, np.zeros(n))

    def calculate(self, name, period=None, map_to=None):
        values = self._household(name)  # one benefit unit per household
        return SimpleNamespace(values=values[self.h] if map_to == "person" else values)


def _build(dataset, baseline, table, period):
    """Stand-in for build_shocked_simulation: a household whose earnings
    changed and which is now entitled claims if the forced node says so."""
    n = baseline.w.size
    earn = np.bincount(baseline.h, table["employment_income"], n)
    new = (earn != baseline.earn) & (earn < ToySim.FLOOR)
    flag = np.where(new, table.attrs["uc_takeup"] == 1.0, baseline.flag)
    return ToySim(table, baseline.h, baseline.w, flag)


@pytest.fixture
def toy(monkeypatch):
    rng = np.random.default_rng(7)
    n_households = 400
    size = rng.integers(1, 5, n_households)
    household = np.repeat(np.arange(n_households), size)
    n = household.size
    weight = rng.uniform(100, 900, n_households)
    persons = pd.DataFrame({
        "person_id": np.arange(n),
        "age": rng.integers(18, 66, n).astype(float),
        "employment_income": np.where(rng.random(n) < 0.8, rng.uniform(5e3, 9e4, n), 0.0),
        "weight": weight[household],
        "sic_division": rng.choice([10, 19, 20, 21, 24, 26, 29, 30, 62, np.nan], n),
    })
    baseline = ToySim(persons, household, weight)
    monkeypatch.setattr(expectation, "build_shocked_simulation", _build)
    monkeypatch.setattr(expectation, "uc_takeup_redraw_diagnostic", lambda table: {})
    monkeypatch.setattr(microcosm, "release_pins", lambda: dict(PINS))
    # each toy household is its own survey household; the real lookup reads the data
    monkeypatch.setattr(run_scenarios, "source_households", lambda ids: np.arange(len(ids)))
    metrics = {"poverty_line_bhc": 9e3, "poverty_line_ahc": 8e3, "gini": runner.gini(
        baseline._household("equiv_hbai_household_net_income"), weight * size)}
    return SimpleNamespace(
        persons=persons, household=household, weight=weight, baseline=baseline,
        metrics=metrics, synthetic=rng.random(n_households) < 0.2,
        equiv=baseline.calculate("equiv_hbai_household_net_income", map_to="person").values,
        region=baseline.calculate("region", map_to="person").values,
    )


def _displacement(schedule):
    return run_scenarios._e3_displacement(schedule, None, True, schedule)


def _shared_passes(toy):
    central = expectation._person_shock(toy.persons, _displacement("full_tariff"))
    return expectation.run_passes(
        None, toy.baseline, toy.persons, _displacement("full_tariff_pharma"), PERIOD,
        toy.metrics, log=lambda *_: None, rank_last=~(central > 0),
    )


def _native_passes(toy, schedule):
    return expectation.run_passes(
        None, toy.baseline, toy.persons, _displacement(schedule), PERIOD, toy.metrics,
        log=lambda *_: None,
    )


def _result(toy, passes, schedule):
    return expectation.expectation_result(
        passes, toy.persons, _displacement(schedule), toy.metrics, toy.equiv, toy.region
    )


# --------------------------------------------------------------------------
# one set of passes for every schedule
# --------------------------------------------------------------------------


def test_rank_last_puts_flagged_members_after_the_others():
    household = np.array([0, 0, 0, 1, 1])
    exposed = np.array([True, True, True, True, False])
    last = np.array([True, False, False, True, False])
    assert expectation.exposure_ranks(household, exposed, last).tolist() == [2, 0, 1, 0, -1]
    assert expectation.exposure_ranks(household, exposed).tolist() == [0, 1, 2, 0, -1]


def test_shared_passes_reproduce_native_central_passes_exactly(toy):
    schedule = "full_tariff"
    shared = _result(toy, _shared_passes(toy), schedule)
    native = _result(toy, _native_passes(toy, schedule), schedule)
    assert shared["omitted_gross_share"] > 0  # some households have three or more
    for key in native:
        if isinstance(native[key], float):
            assert shared[key] == pytest.approx(native[key], rel=1e-9, abs=1e-9), key
        if isinstance(native[key], int) and key != "n_simulation_passes":
            assert shared[key] == native[key], key


@pytest.mark.parametrize("schedule", ["epd", "measured"])
def test_schedules_sparing_other_divisions_on_shared_passes(toy, schedule):
    shared = _result(toy, _shared_passes(toy), schedule)
    native = _result(toy, _native_passes(toy, schedule), schedule)
    assert shared["exposed_records"] == native["exposed_records"]
    assert shared["target_gross_earnings_loss"] == native["target_gross_earnings_loss"]
    # Only pairs in households with three or more workers in the passes can
    # differ (the toy sample is far denser in them than the survey), and the
    # dropped share is reported.
    assert 0 < native["omitted_gross_share"] <= shared["omitted_gross_share"] < 0.02
    assert shared["cushioning_rate"] == pytest.approx(native["cushioning_rate"], abs=1e-3)


def test_passes_that_miss_a_shocked_worker_are_rejected(toy):
    with pytest.raises(ValueError, match="do not displace"):
        _result(toy, _native_passes(toy, "full_tariff"), "full_tariff_pharma")


# --------------------------------------------------------------------------
# excluding synthetic households
# --------------------------------------------------------------------------


def test_dropping_households_equals_rerunning_on_the_kept_sample(toy):
    passes = _shared_passes(toy)
    kept, keep = expectation.drop_households_from_persons(
        toy.persons, toy.household, toy.weight, toy.synthetic
    )
    cut = expectation.drop_households_from_passes(passes, toy.synthetic)
    assert cut.household_weight.sum() == pytest.approx(toy.weight.sum())
    out = expectation.expectation_result(
        cut, kept, _displacement("full_tariff"), toy.metrics, toy.equiv[keep], toy.region[keep]
    )
    # rerun from scratch on a sample that never held the synthetic households
    w = toy.weight[~toy.synthetic] * toy.weight.sum() / toy.weight[~toy.synthetic].sum()
    index = (np.cumsum(~toy.synthetic) - 1)[toy.household[keep]]
    small = SimpleNamespace(
        persons=kept, baseline=ToySim(kept, index, w), metrics=toy.metrics,
        equiv=toy.equiv[keep], region=toy.region[keep],
    )
    fresh = _result(small, _native_passes(small, "full_tariff"), "full_tariff")
    for key in ("target_gross_earnings_loss", "cushioning_rate", "exposed_records",
                "exchequer_cost_mean", "cushioning_rate_sampling_se",
                "poverty_rate_change_bhc_mean"):
        assert out[key] == pytest.approx(fresh[key]), key
    # the same rate as zero weights on the full sample
    zero = toy.weight * ~toy.synthetic
    zeroed = dataclasses.replace(passes, household_weight=zero)
    expected, _ = expectation.expected_household_changes(
        zeroed, expectation._person_shock(toy.persons, _displacement("full_tariff")), 0.8
    )
    rate = 1 - (zero * expected[NET]).sum() / (zero * expected["employment_income"]).sum()
    assert out["cushioning_rate"] == pytest.approx(rate)


def test_exclusion_needs_one_flag_per_household_and_something_left(toy):
    with pytest.raises(ValueError, match="one entry per household"):
        expectation._kept(toy.household, toy.weight, np.zeros(3, dtype=bool))
    with pytest.raises(ValueError, match="no household weight"):
        expectation._kept(toy.household, toy.weight, np.ones(toy.weight.size, dtype=bool))


def test_flag_is_matched_on_household_id_not_order():
    flag = run_scenarios.align_flag([3, 1, 2], [True, False, False], [1, 2, 3])
    assert flag.tolist() == [False, False, True]
    with pytest.raises(ValueError, match="not in the file"):
        run_scenarios.align_flag([1, 2], [True, False], [1, 9])


def test_sic_table_by_record_type_suppresses_small_cells():
    persons = pd.DataFrame({
        "employment_income": [1000.0] * 60 + [0.0] * 5,
        "weight": [2.0] * 65,
        "sic_division": [29.0] * 20 + [62.0] * 10 + [np.nan] * 10
        + [29.0] * 5 + [np.nan] * 15 + [29.0] * 5,
    })
    synthetic = np.array([False] * 40 + [True] * 20 + [False] * 5)
    out = run_scenarios.sic_by_synthetic(
        persons, synthetic, np.where(persons["sic_division"] == 29, 0.01, 0.0)
    )
    assert out["survey"]["employee_records"] == 40
    assert out["survey"]["share_known_division"] == pytest.approx(0.75)
    assert out["survey"]["share_in_shocked_divisions"] == pytest.approx(0.5)
    assert out["survey"]["share_of_gross_loss"] == pytest.approx(0.8)
    assert out["synthetic"]["share_known_division"] is None  # five records
    assert out["synthetic"]["share_of_gross_loss"] is None
    assert out["synthetic"]["share_known_division_unweighted"] is None


# --------------------------------------------------------------------------
# run_e3 end to end on the toy model, then the macros
# --------------------------------------------------------------------------


def test_run_e3_writes_every_variant_and_the_macros_read_them(toy, monkeypatch, tmp_path):
    monkeypatch.setattr(
        runner, "_baseline_and_persons", lambda *_: (None, toy.baseline, toy.persons)
    )
    monkeypatch.setattr(runner, "_metrics", lambda *_: toy.metrics)
    ids = toy.baseline._household("household_id")
    monkeypatch.setattr(
        run_scenarios, "synthetic_households",
        lambda wanted: run_scenarios.align_flag(ids, toy.synthetic, wanted),
    )
    cache = tmp_path / "cache"
    run_scenarios.run_e3(PERIOD, tmp_path, cache)
    assert {p.name for p in cache.iterdir()} == {"jsa26_2026.pkl", "nojsa_2026.pkl"}
    results = {p.stem: json.loads(p.read_text()) for p in tmp_path.glob("*.json")}
    schedules = ("full_tariff", "full_tariff_obr_low", "full_tariff_pharma", "epd",
                 "measured", "full_tariff_nosyn")
    assert set(results) == {
        *(f"{s}_{m}" for s in schedules for m in ("displacement", "wage_cut")),
        "full_tariff_displacement_no_jsa", "full_tariff_obr_low_displacement_no_jsa",
        "e3_synthetic_sic",
    }
    assert all(r["provenance"] == PINS for r in results.values())
    # same schema as the central file, whatever the variant
    for margin in ("displacement", "wage_cut"):
        keys = set(results[f"full_tariff_{margin}"])
        for s in schedules:
            assert set(results[f"{s}_{margin}"]) - {"synthetic_excluded"} == keys, s
            assert results[f"{s}_{margin}"]["margin"] == margin

    central = {"Disp": results["full_tariff_displacement"], "Wage": results["full_tariff_wage_cut"]}
    names = set()
    for stem, prefix in emit_e3_macros.VARIANTS.items():
        m = emit_e3_macros.variant_macros(
            stem, results[f"{prefix}_displacement"], results[f"{prefix}_wage_cut"], central
        )
        assert {f"EThree{stem}GrossM", f"EThree{stem}DispRatePct", f"EThree{stem}WageRatePct",
                f"EThree{stem}DispTaxBenRatePct", f"EThree{stem}WageTaxBenRatePct"} <= set(m)
        names |= set(m)
    names |= set(emit_e3_macros.synthetic_sic_macros(results["e3_synthetic_sic"]))
    assert all(n.isalpha() for n in names)
    old = (emit_e3_macros.RESULTS / "generated_e3.tex").read_text()
    assert not [n for n in names if old.count(f"\\{n}}}") > 1]  # defined once
    emit_e3_macros.check_pharma_exempt(
        central["Disp"], results["full_tariff_pharma_displacement"]
    )
    with pytest.raises(ValueError, match="pharmaceuticals and petroleum exempt"):
        emit_e3_macros.check_pharma_exempt(central["Disp"], central["Disp"])


def test_variant_from_another_data_version_is_refused(toy, monkeypatch, tmp_path):
    monkeypatch.setattr(
        runner, "_baseline_and_persons", lambda *_: (None, toy.baseline, toy.persons)
    )
    monkeypatch.setattr(runner, "_metrics", lambda *_: toy.metrics)
    run_scenarios.run_e3(PERIOD, tmp_path, None, ("variants",))
    disp, wage = (json.loads((tmp_path / f"epd_{m}.json").read_text())
                  for m in ("displacement", "wage_cut"))
    stale = {**disp, "provenance": {**PINS, "certified_data_build_id": "older"}}
    with pytest.raises(ValueError, match="different model or data version"):
        emit_e3_macros.variant_macros("Epd", disp, wage, {"Disp": stale, "Wage": wage})


def test_pass_cache_inside_the_repository_is_refused(tmp_path):
    with pytest.raises(ValueError, match="inside the repository"):
        run_scenarios.run_e3(PERIOD, tmp_path, run_scenarios.Path(".cache/e3_passes"))


def test_partial_runs_write_only_their_part(toy, monkeypatch, tmp_path):
    monkeypatch.setattr(
        runner, "_baseline_and_persons", lambda *_: (None, toy.baseline, toy.persons)
    )
    monkeypatch.setattr(runner, "_metrics", lambda *_: toy.metrics)
    run_scenarios.run_e3(PERIOD, tmp_path, None, ("variants",))
    assert {p.stem for p in tmp_path.glob("*.json")} == {
        f"{s}_{m}" for s in run_scenarios.E3_VARIANT_SCHEDULES
        for m in ("displacement", "wage_cut")
    }


def test_wage_cut_wrapper_is_the_two_steps(toy):
    scenario = run_scenarios.ALL_PRESETS["epd_wage_cut"]
    result, expected = expectation.wage_cut_expectation_result(
        None, toy.baseline, toy.persons, scenario, PERIOD, toy.metrics, toy.equiv,
        toy.region, log=lambda *_: None, return_household_changes=True,
    )
    shock = expectation._person_shock(toy.persons, scenario)
    gross = float((shock * toy.persons["employment_income"] * toy.persons["weight"]).sum())
    assert result["gross_earnings_loss"] == pytest.approx(gross)
    assert -(toy.weight * expected[NET]).sum() == pytest.approx(result["net_disposable_loss"])
    other = run_scenarios.ALL_PRESETS["full_tariff_wage_cut"]
    nodes = expectation.run_wage_cut_nodes(
        None, toy.baseline, toy.persons, scenario, PERIOD, toy.metrics, log=lambda *_: None
    )
    with pytest.raises(ValueError, match="nodes are for"):
        expectation.summarise_wage_cut(nodes, toy.persons, other, toy.equiv, toy.region)
