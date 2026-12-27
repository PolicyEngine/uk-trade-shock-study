"""Run all tariff/margin presets and write results to results/.

Usage: python analysis/run_scenarios.py [--data-dir DATA] [--period 2026]
       [--n-draws 100] [--scenarios full_tariff_displacement ...]
       python analysis/run_scenarios.py --e3     (the paper's E3 results)
       python analysis/run_scenarios.py --e3 --e3-part wage_cut   (wage cut only)

The paper's E3 files are produced by two commands:
    run_scenarios.py --n-draws 20 --scenarios full_tariff_displacement
        -> results/full_tariff_displacement_bernoulli.json (comparator)
    run_scenarios.py --e3
        -> results/full_tariff_displacement{,_no_jsa}.json,
           results/full_tariff_obr_low_displacement{,_no_jsa}.json,
           results/full_tariff{,_obr_low}_wage_cut.json,
           results/{full_tariff_pharma,epd,measured}_{displacement,wage_cut}.json
           (part ``variants``), and results/full_tariff_nosyn_*.json and
           results/e3_synthetic_sic.json (part ``no_synthetic``)
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from tariff_pipeline.runner import json_value, run_monte_carlo
from tariff_pipeline.shocks import (
    MIXED_CENTRAL_PRESETS,
    TRANSITION_PRESETS,
    PRESETS,
    RENT_SHARING_PRESETS,
    TradeShockScenario,
)
from tariff_pipeline.exposure import ELASTICITY_SCENARIOS

#: The MEASURED family: per-division shocks from the realised HMRC OTS
#: outturn (exposure.MEASURED_SCENARIO; built by build_measured_shocks.py)
#: rather than elasticity x tariff. One tariff scenario (the outturn embeds
#: the EPD), run under the displacement and wage-cut margins.
MEASURED_PRESETS = {
    f"measured_{margin}": TradeShockScenario(f"measured_{margin}", "measured", margin)
    for margin in ("displacement", "wage_cut")
}
# Literature-disciplined mixed sensitivity: {tariff}_rentsharing runs the mixed
# margin with displacement_share = 1 - RENT_SHARING_ELASTICITY = 0.85, so
# survivor wage cuts absorb 15% of each imposed sector wage-bill loss. A
# rent-sharing elasticity does not identify this decomposition one-for-one.
ALL_PRESETS = {
    **PRESETS,
    **MEASURED_PRESETS,
    **RENT_SHARING_PRESETS,
    **MIXED_CENTRAL_PRESETS,
    **TRANSITION_PRESETS,
}
OBR_LOW_PRESETS = {
    f"full_tariff_obr_low_{margin}": TradeShockScenario(
        f"full_tariff_obr_low_{margin}",
        "full_tariff",
        margin,
        elasticity=ELASTICITY_SCENARIOS["obr_low"],
    )
    for margin in ("displacement", "wage_cut")
}
ALL_PRESETS.update(OBR_LOW_PRESETS)
#: The earlier schedule: pharma and petroleum at 10% (exposure.py).
PHARMA_PRESETS = {
    f"full_tariff_pharma_{margin}": TradeShockScenario(
        f"full_tariff_pharma_{margin}", "full_tariff_pharma", margin
    )
    for margin in ("displacement", "wage_cut")
}
ALL_PRESETS.update(PHARMA_PRESETS)

#: E3 (referee rerun). The displacement margin is evaluated by the
#: exact-expectation design (tariff_pipeline/expectation.py) with the New
#: Style JSA approximation ON in the central case and OFF as a variant. The
#: wage-cut margin displaces nobody and is deterministic apart from the UC
#: claiming re-draw, which is mixed exactly from an all-claim and a
#: none-claim simulation -- the same take-up treatment as the displacement
#: margin (expectation.wage_cut_expectation_result). It formerly averaged
#: three random claiming draws.
#: ``variants`` runs the other tariff schedules through both margins (New
#: Style JSA on). Their displacement results come from the SAME simulation
#: passes as the central case; each wage cut needs its own two simulations.
#: ``no_synthetic`` drops the households the Microcosm build created to carry
#: top incomes and rescales the rest: a reweighting, no extra simulation.
E3_PARTS = ("displacement", "wage_cut", "variants", "no_synthetic")
#: Every goods division has a positive shock here, so passes run on this
#: schedule cover every other one (see expectation.py).
E3_WIDEST_SCHEDULE = "full_tariff_pharma"
E3_VARIANT_SCHEDULES = ("full_tariff_pharma", "epd", "measured")
SYNTHETIC_COLUMN = "household_is_spi_synthetic"
#: Smallest number of sample records behind a published SIC cell.
MIN_CELL_RECORDS = 10
#: Broad groups of SIC 2007 divisions (inclusive bounds).
SIC_GROUPS = {
    "agriculture_mining_01_09": (1, 9),
    "manufacturing_10_33": (10, 33),
    "utilities_construction_35_43": (35, 43),
    "trade_45_47": (45, 47),
    "services_49_99": (49, 99),
}
E3_ELASTICITIES = {
    "full_tariff": None,  # scenario default
    "full_tariff_obr_low": ELASTICITY_SCENARIOS["obr_low"],
}

#: Result names owned by the exact-expectation run (see ``main``).
E3_EXACT_OUTPUTS = (
    "full_tariff_displacement",
    "full_tariff_obr_low_displacement",
    "full_tariff_pharma_displacement",
    "epd_displacement",
    "measured_displacement",
)


def _e3_displacement(
    prefix: str, elasticity, new_style_jsa: bool, schedule: str = "full_tariff"
) -> TradeShockScenario:
    kwargs = {} if elasticity is None else {"elasticity": elasticity}
    name = f"{prefix}_displacement" + ("" if new_style_jsa else "_no_jsa")
    return TradeShockScenario(
        name, schedule, "displacement", new_style_jsa=new_style_jsa, **kwargs
    )


def synthetic_households(household_ids: np.ndarray) -> np.ndarray:
    """SPI-synthetic flag per household, aligned on ``household_id``.

    The column second_stage_energy.synthetic_mask reads, matched on the id
    rather than on file order.
    """
    from uk_trade_shock_study.microcosm import dataset_path

    frame = pd.read_hdf(dataset_path(), "household")
    return align_flag(frame["household_id"], frame[SYNTHETIC_COLUMN], household_ids)


def source_households(household_ids: np.ndarray) -> np.ndarray:
    """Survey household behind each household record, aligned on ``household_id``."""
    from uk_trade_shock_study.microcosm import dataset_path

    frame = pd.read_hdf(dataset_path(), "household")
    source = frame["source_household_id"]
    if source.isna().any():
        raise ValueError("a household record has no source household")
    return align_flag(frame["household_id"], pd.factorize(source)[0], household_ids, "int64")


def align_flag(ids, flag, wanted_ids, dtype=bool) -> np.ndarray:
    """``flag`` (indexed by ``ids``) in the order of ``wanted_ids``."""
    lookup = pd.Series(np.asarray(flag, dtype=dtype), index=np.asarray(ids).astype("int64"))
    if not lookup.index.is_unique:
        raise ValueError("household ids are not unique")
    wanted = np.asarray(wanted_ids).astype("int64")
    missing = ~np.isin(wanted, lookup.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} simulation households are not in the file")
    return lookup.loc[wanted].to_numpy(dtype=dtype)


def sic_by_synthetic(persons: pd.DataFrame, synthetic: np.ndarray, shock: np.ndarray) -> dict:
    """How the industry code is spread over employees (positive employment
    income) on SPI-synthetic and on survey records. Aggregates only; a cell
    resting on 1 to MIN_CELL_RECORDS - 1 records is reported as null.
    """
    earnings = persons["employment_income"].to_numpy(dtype=float)
    weight = persons["weight"].to_numpy(dtype=float)
    division = persons["sic_division"].to_numpy(dtype=float)
    shock = np.asarray(shock, dtype=float)
    employee = earnings > 0
    loss = shock * earnings * weight
    total_loss = float(loss[employee].sum())
    out = {}
    for label, group in (("synthetic", synthetic), ("survey", ~np.asarray(synthetic))):
        mask = employee & group
        w_total = float(weight[mask].sum())

        def share(cell, values=weight, total=w_total):
            records = int((mask & cell).sum())
            if 0 < records < MIN_CELL_RECORDS or not total > 0:
                return None
            return float(values[mask & cell].sum() / total)

        known = np.isfinite(division)
        out[label] = {
            "employee_records": int(mask.sum()),
            "employees_weighted": w_total,
            "share_known_division": share(known),
            "share_known_division_unweighted": share(
                known, np.ones_like(weight), float(mask.sum())
            ),
            "share_in_shocked_divisions": share(shock > 0),
            "share_of_gross_loss": share(shock > 0, loss, total_loss),
            "share_by_sic_group": {
                name: share((division >= lo) & (division <= hi))
                for name, (lo, hi) in SIC_GROUPS.items()
            },
        }
    return out


def summarise_draws(payload: dict) -> dict:
    """Replace single Monte Carlo draws by summaries across them.

    One displacement draw rests on a few dozen survey records, and one record
    can carry most of its loss, so a draw's own loss, regions and deciles are
    close to that person's figures. The repository is public and the microdata
    are licensed: only statistics across the draws are written.
    """
    draws = payload.get("draws")
    if not draws:
        return payload

    def column(key: str) -> np.ndarray:
        return np.array([d[key] for d in draws], dtype=float)

    rates, gross, net = map(
        column, ("cushioning_rate", "gross_earnings_loss", "net_disposable_loss")
    )
    ratio = net.mean() / gross.mean()
    # linearised SE of the pooled (ratio-of-means) rate over draws
    z = (net - ratio * gross) / gross.mean()
    summary = {
        "cushioning_rate": {
            "mean": rates.mean(),
            "sd": rates.std(ddof=1) if len(rates) > 1 else None,
            "min": rates.min(),
            "max": rates.max(),
            "pooled": 1 - ratio,
            "pooled_se": np.sqrt(z.var(ddof=1) / len(z)) if len(z) > 1 else None,
        },
        "gross_earnings_loss": {
            "mean": gross.mean(),
            "min": round(gross.min(), -6),
            "max": round(gross.max(), -6),
        },
        "affected_records_mean": column("affected_records").mean(),
        "effective_loss_records_mean": column("effective_loss_records").mean(),
        "max_record_loss_share_mean": column("max_record_loss_share").mean(),
    }
    return {**{k: v for k, v in payload.items() if k != "draws"}, "draw_summary": summary}


def write_json(payload: dict, path: Path, provenance: dict) -> None:
    """Write a results file with the model and data versions it came from."""
    path.write_text(
        json.dumps(
            json_value({**payload, "provenance": provenance}), indent=2, allow_nan=False
        )
    )


def check_outside_repo(path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    if Path(path).resolve().is_relative_to(root):
        raise ValueError(
            f"--pass-cache {path} is inside the repository; the pickles are "
            "record-level microdata derivatives and must be kept outside it"
        )


def _report(name: str, out: dict) -> None:
    split = {
        k: round(100 * v, 2)
        for k, v in out["cushion_component_shares"]["share_of_gross_loss"].items()
    }
    omitted = (
        f", omitted {100 * out['omitted_gross_share']:.4f}% of gross"
        if "omitted_gross_share" in out else ""
    )
    print(
        f"{name}: gross £{out['target_gross_earnings_loss'] / 1e6:,.1f}m, "
        f"cushioning {100 * out['cushioning_rate']:.2f}% "
        f"(sampling SE {100 * out['cushioning_rate_sampling_se']:.2f}){omitted}, "
        f"split of gross {split}"
    )


def run_e3(
    period: int,
    results: Path,
    pass_cache: Path | None = None,
    parts: tuple[str, ...] = E3_PARTS,
) -> None:
    """Exact-expectation displacement and exact-take-up wage cut for E3.

    Every file written carries the model and data versions (``provenance``).
    ``pass_cache`` pickles the passes (``jsa26_<period>.pkl``,
    ``nojsa_<period>.pkl``); they are record-level, so a directory inside the
    repository is refused. Passes already there are read back if they carry the
    installed build's stamp (analysis/pass_cache.py).
    """
    if pass_cache is not None:
        check_outside_repo(pass_cache)

    from analysis.pass_cache import load_or_build
    from tariff_pipeline.expectation import (
        drop_households_from_nodes,
        drop_households_from_passes,
        drop_households_from_persons,
        expectation_result,
        run_passes,
        run_wage_cut_nodes,
        summarise_wage_cut,
        validate_against_draw,
    )
    from tariff_pipeline.shocks import _person_shock
    from tariff_pipeline.runner import _baseline_and_persons, _metrics
    from uk_trade_shock_study.microcosm import release_pins

    dataset, baseline, persons = _baseline_and_persons(None, None, period)
    base_metrics = _metrics(baseline, period)
    equiv = baseline.calculate(
        "equiv_hbai_household_net_income", period=period, map_to="person"
    ).values
    region = baseline.calculate("region", period=period, map_to="person").values.astype(str)

    provenance = release_pins()

    def write(payload, name):
        write_json(payload, results / f"{name}.json", provenance)

    hh_ids = baseline.calculate("household_id", period=period, map_to="household").values
    cluster = source_households(hh_ids)

    def cached(name, build):
        path = pass_cache / f"{name}_{period}.pkl" if pass_cache is not None else None
        return load_or_build(path, build)

    exclusion = None
    if "no_synthetic" in parts:
        hh_weight = np.asarray(
            baseline.calculate("household_weight", period=period, map_to="household").values,
            dtype=float,
        )
        hh_equiv = baseline.calculate(
            "equiv_hbai_household_net_income", period=period, map_to="household"
        ).values
        household = pd.Index(hh_ids).get_indexer(
            baseline.calculate("household_id", period=period, map_to="person").values
        )
        synthetic = synthetic_households(hh_ids)
        kept_persons, keep = drop_households_from_persons(
            persons, household, hh_weight, synthetic
        )
        exclusion = {
            "column": SYNTHETIC_COLUMN,
            "household_records_excluded": int(synthetic.sum()),
            "household_records_kept": int((~synthetic).sum()),
            "household_weight_share_excluded": float(
                hh_weight[synthetic].sum() / hh_weight.sum()
            ),
            "method": (
                "synthetic households given zero weight and left out of record "
                "counts; remaining household weights scaled to the original "
                "total. Same simulations as the full sample. Poverty lines stay "
                "at the full-sample baseline; deciles and the Gini are "
                "recomputed on the kept households."
            ),
        }
        central_shock = _person_shock(persons, ALL_PRESETS["full_tariff_wage_cut"])
        write(
            {
                "period": period,
                "scenario": "full_tariff",
                "population": "persons with positive employment income",
                "min_cell_records": MIN_CELL_RECORDS,
                "synthetic_excluded": exclusion,
                **sic_by_synthetic(persons, synthetic[household], central_shock),
            },
            "e3_synthetic_sic",
        )

    # ---- displacement: one set of passes on the widest schedule serves every
    # schedule, elasticity and weighting that keeps New Style JSA on.
    if {"displacement", "variants", "no_synthetic"} & set(parts):
        central = _e3_displacement("full_tariff", None, True)
        widest = _e3_displacement(E3_WIDEST_SCHEDULE, None, True, E3_WIDEST_SCHEDULE)
        passes = cached("jsa26", lambda: run_passes(
            dataset, baseline, persons, widest, period, base_metrics,
            rank_last=~(_person_shock(persons, central) > 0),
        ))
        validation = validate_against_draw(
            dataset, baseline, persons, central, passes, period, seed=0
        )
        print(f"[expectation] validation draw: {validation}")
        scenarios = []
        if "displacement" in parts:
            scenarios += [
                _e3_displacement(prefix, elasticity, True)
                for prefix, elasticity in E3_ELASTICITIES.items()
            ]
        if "variants" in parts:
            scenarios += [
                _e3_displacement(schedule, None, True, schedule)
                for schedule in E3_VARIANT_SCHEDULES
            ]
        for scenario in scenarios:
            out = expectation_result(
                passes, persons, scenario, base_metrics, equiv, region, cluster
            )
            out["validation_draw"] = validation
            write(out, scenario.name)
            _report(scenario.name, out)
        if exclusion is not None:
            out = expectation_result(
                drop_households_from_passes(passes, synthetic), kept_persons, central,
                base_metrics, equiv[keep], region[keep], cluster[~synthetic],
            )
            out["validation_draw"] = validation  # of the shared passes
            out["synthetic_excluded"] = exclusion
            write(out, "full_tariff_nosyn_displacement")
            _report("full_tariff_nosyn_displacement", out)
        del passes

    # ---- displacement without New Style JSA: its own passes
    if "displacement" in parts:
        central = _e3_displacement("full_tariff", None, False)
        passes = cached("nojsa", lambda: run_passes(
            dataset, baseline, persons, central, period, base_metrics
        ))
        validation = validate_against_draw(
            dataset, baseline, persons, central, passes, period, seed=0
        )
        print(f"[expectation] validation draw: {validation}")
        for prefix, elasticity in E3_ELASTICITIES.items():
            scenario = _e3_displacement(prefix, elasticity, False)
            out = expectation_result(
                passes, persons, scenario, base_metrics, equiv, region, cluster
            )
            out["validation_draw"] = validation
            write(out, scenario.name)
            _report(scenario.name, out)
        del passes

    # ---- wage cut: two simulations per schedule and elasticity
    wage_names = []
    if "wage_cut" in parts or "no_synthetic" in parts:
        wage_names.append("full_tariff_wage_cut")
    if "wage_cut" in parts:
        wage_names.append("full_tariff_obr_low_wage_cut")
    if "variants" in parts:
        wage_names += [f"{schedule}_wage_cut" for schedule in E3_VARIANT_SCHEDULES]
    for name in wage_names:
        scenario = ALL_PRESETS[name]
        nodes = run_wage_cut_nodes(
            dataset, baseline, persons, scenario, period, base_metrics
        )
        if name != "full_tariff_wage_cut" or "wage_cut" in parts:
            out, _ = summarise_wage_cut(
                nodes, persons, scenario, equiv, region, cluster
            )
            write(out, name)
            _report(name, out)
        if name == "full_tariff_wage_cut" and exclusion is not None:
            out, _ = summarise_wage_cut(
                drop_households_from_nodes(nodes, synthetic, hh_equiv),
                kept_persons, scenario, equiv[keep], region[keep], cluster[~synthetic],
            )
            out["synthetic_excluded"] = exclusion
            write(out, "full_tariff_nosyn_wage_cut")
            _report("full_tariff_nosyn_wage_cut", out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--period", type=int, default=2026)
    parser.add_argument("--n-draws", type=int, default=100)
    parser.add_argument("--scenarios", nargs="*", default=list(ALL_PRESETS))
    parser.add_argument(
        "--e3",
        action="store_true",
        help="run the E3 set: exact-expectation displacement (with and "
        "without New Style JSA, central and OBR-low elasticity), the wage "
        "cut with the take-up re-draw mixed exactly, the other tariff "
        "schedules and the run without synthetic households; ignores "
        "--scenarios and --n-draws",
    )
    parser.add_argument(
        "--e3-part",
        nargs="*",
        choices=E3_PARTS,
        default=list(E3_PARTS),
        help="with --e3: which parts to (re)run",
    )
    parser.add_argument(
        "--pass-cache",
        default=None,
        help="directory OUTSIDE the repository to pickle the E3 passes in "
        "(record-level data)",
    )
    args = parser.parse_args()
    if args.e3:
        results = Path("results")
        results.mkdir(exist_ok=True)
        run_e3(
            args.period,
            results,
            Path(args.pass_cache) if args.pass_cache else None,
            tuple(args.e3_part),
        )
        return

    data = Path(args.data_dir)
    dataset = None  # certified Microcosm UK via policyengine.py
    # SIC comes from the h5's sic_industry_division variable; pass
    # adult_tab_path=... to run_monte_carlo to use the legacy adult.tab join.
    results = Path("results")
    results.mkdir(exist_ok=True)

    # Print the imposed aggregate gross earnings stress per scenario.
    from uk_trade_shock_study.microcosm import microsimulation, release_pins

    from tariff_pipeline.exposure import (
        sector_earnings_shocks,
        simulation_sic_division,
    )

    provenance = release_pins()
    sim = microsimulation()
    sic = simulation_sic_division(sim, args.period)
    emp = sim.calculate("employment_income", period=args.period, map_to="person").values
    w = sim.calculate("person_weight", period=args.period, map_to="person").values
    for tariff in ("full_tariff", "full_tariff_pharma", "epd", "measured"):
        shock = pd.Series(sic).map(sector_earnings_shocks(tariff)).fillna(0.0).to_numpy()
        loss = float((shock * emp * w).sum())
        print(f"[calibration] {tariff}: aggregate gross earnings loss £{loss / 1e9:.2f}bn/yr")

    for name in args.scenarios:
        result = run_monte_carlo(
            dataset, ALL_PRESETS[name], period=args.period, n_draws=args.n_draws
        )
        # results/{name}.json for the E3 displacement scenarios is the
        # exact-expectation estimate written by --e3; a Monte Carlo run of
        # the same preset (Bernoulli draws, no New Style JSA) is the
        # COMPARATOR and must not overwrite it.
        suffix = "_bernoulli" if name in E3_EXACT_OUTPUTS else ""
        write_json(summarise_draws(asdict(result)), results / f"{name}{suffix}.json", provenance)
        print(
            f"{name}: exchequer £{result.exchequer_cost_mean/1e9:.2f}bn "
            f"(SD {result.exchequer_cost_sd/1e9:.2f}), "
            f"poverty BHC {result.poverty_rate_change_bhc_mean*100:+.2f}pp, "
            f"gini {result.gini_change_mean:+.4f}"
        )


if __name__ == "__main__":
    main()
