"""The April-2022 uprating lag priced as a parameters-only counterfactual.

Benefits were uprated in April 2022 by 3.1 per cent (September 2021 CPI)
while prices rose 10.1 per cent over the year to September 2022.  The
vintage run (vintage_and_tca.py) prices the withheld 7.0 points by scaling
the whole 2022-23 -> 2023-24 rulebook difference, which bundles every
parameter change between the two years.  This script isolates the lag:

* same households, 2022-23 rules in both runs (inputs copied into 2022);
* counterfactual: every benefit amount that the April 2022 order raised by
  3.1 per cent is set, for 2022 only, to the value a 10.1 per cent rise
  would have given -- its 2022-23 value times 1.101/1.031, which is its
  2021-22 value times 1.101 up to the order's rounding (and, for the
  Universal Credit standard allowance, excludes the temporary GBP 20
  uplift that sat in the 2021-22 parameter);
* everything else (tapers, thresholds not in the order, taxes, the
  cost-of-living payments) stays at 2022-23 law;
* cost = change in the aggregate of the cash benefits, by benefit;
* by equivalised-income decile (the household stage's deciles, ranked at
  the stage's rulebook year): the lag cost per household, as a share of the
  decile's counterfactual energy shock on the stage's central price-path
  convention, and netted against the 2022-23 Cost of Living Payments.

The parameter list is built from the model, not typed in: every currency
parameter under gov.dwp and gov.hmrc.child_benefit whose 2022-23 value is
its 2021-22 value raised by 3.1 per cent (ratio within rounding tolerance),
plus the four Universal Credit standard allowances (whose 2021-22 value
carries the uplift, so the ratio test cannot see their 3.1 per cent rise).
The model's own uprating metadata (gov.benefit_uprating_cpi) is used as a
cross-check and the comparison is reported.  Parameters that rose 3.1 per
cent but are earnings rules or charge schedules rather than benefit amounts
are excluded by name and listed.

Robustness of "payments minus shortfall" by decile (central run only):

* the same reform at 9.0 per cent, the twelve-month CPI rate of April 2022
  itself, in place of 10.1 per cent (one more simulation);
* 95 per cent sampling intervals at both rates from the clustered household
  bootstrap of fig_extra.py: source survey households resampled with
  replacement, same number of resamples and seed, deciles re-ranked inside
  each resample.  Imputation and calibration uncertainty are not captured;
* the SPI-synthetic records dropped as in second_stage_energy.py
  --exclude-synthetic (zero weight, household total kept, deciles re-ranked).

Run:  python uprating_lag_reform.py [--deflate]
Emits results/uprating_lag_reform.json and results/generated_lagreform.tex
(copied to paper/).
"""

import argparse
import json
import shutil

import numpy as np

from fig_extra import N_BOOT, SEED, deciles_of
from microcosm import release_pins
from second_stage_energy import (P, PAPER_DIR, RESULTS_DIR, UPRATED_CASH,
                                 col_components, energy_convention, load_sim,
                                 synthetic_mask, weighted, wmean)

RULE_YEAR = 2022
APPLIED = P["uprating_applied_apr_2022"]      # 3.1%
COUNTERFACTUAL = P["cpi_sep_2022_yoy"]        # 10.1%
FACTOR = (1 + COUNTERFACTUAL) / (1 + APPLIED)
# Robustness variant: the CPI twelve-month rate in the month the uprating took
# effect, April 2022 (DATA: ONS series D7G7, 9.0 per cent).
APRIL_2022_CPI = 0.090
FACTOR_NINE = (1 + APRIL_2022_CPI) / (1 + APPLIED)
RATIO_BAND = (1.024, 1.038)                   # 3.1% up to weekly-rate rounding
ROOTS = ("gov.dwp.", "gov.hmrc.child_benefit.")
UC_STANDARD_ALLOWANCE = "gov.dwp.universal_credit.standard_allowance.amount."
# Rose 3.1 per cent but are not benefit amounts.
EXCLUDED = ("gov.dwp.carers_allowance.earnings_limit",       # earnings rule
            "gov.dwp.housing_benefit.ineligible_charges.",   # meal charges
            ".threshold")                                    # income bands
PENSIONER = ["state_pension", "pension_credit", "attendance_allowance"]
# Components the model carries as reported amounts rather than as rules, so
# a parameter reform cannot move them.  They are never folded silently into
# the rules-priced figure: where the reform leaves one unchanged, a
# separately labelled mechanical add-on (its 2022-23 aggregate times the
# same 1.101/1.031 - 1) is reported beside it.
REPORTED_HELD = ["esa_income", "jsa_income", "additional_state_pension"]
# Additional State Pension (SERPS/S2P and protected payments) is uprated by
# September CPI through this index rather than through a rate parameter
# (it rose 3.1 per cent in April 2022 with everything else).  Its 2022
# value is raised by the same factor; no other variable reads the index.
SEPTEMBER_CPI_INDEX = "gov.economic_assumptions.indices.september_cpi_uprating"
STATE_PENSION_PARTS = ["basic_state_pension", "new_state_pension",
                       "additional_state_pension"]


def lag_parameters():
    """(selected, excluded, metadata_only) parameter lists from the model."""
    from policyengine_core.parameters import Parameter
    from policyengine_uk.system import system

    def uprated_by(p):
        u = p.metadata.get("uprating")
        return u if isinstance(u, str) else (u or {}).get("parameter") \
            if isinstance(u, dict) else None

    selected, excluded, metadata_only, seen = {}, [], [], set()
    for p in system.parameters.gov.get_descendants():
        if not isinstance(p, Parameter) or p.name in seen:
            continue
        seen.add(p.name)
        if not p.name.startswith(ROOTS) or p.metadata.get("unit") != "currency-GBP":
            continue
        try:
            v21, v22, jan = (p(f"{RULE_YEAR - 1}-12-31"), p(f"{RULE_YEAR}-12-31"),
                             p(f"{RULE_YEAR}-01-01"))
        except Exception:  # noqa: BLE001 - parameter undefined in these years
            continue
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                   for x in (v21, v22, jan)) or not v21:
            continue
        is_sa = p.name.startswith(UC_STANDARD_ALLOWANCE)
        in_band = RATIO_BAND[0] <= v22 / v21 <= RATIO_BAND[1]
        flagged = uprated_by(p) == "gov.benefit_uprating_cpi"
        if not (in_band or is_sa):
            if flagged:
                metadata_only.append({"parameter": p.name, "value_2021": v21,
                                      "value_2022": v22})
            continue
        if any(p.name == e or (e.endswith(".") and p.name.startswith(e))
               or (e.startswith(".") and p.name.endswith(e)) for e in EXCLUDED):
            excluded.append(p.name)
            continue
        if jan != v22:
            raise ValueError(f"{p.name} changes within {RULE_YEAR}; the "
                             "calendar-year reform would misdate it")
        selected[p.name] = {"value_2021": v21, "value_2022": v22,
                            "counterfactual_2022": v22 * FACTOR,
                            "model_metadata_cpi_uprated": flagged,
                            "selected_by": "uc_standard_allowance" if is_sa
                            else "3.1% ratio"}
    return selected, excluded, metadata_only


def build_reform(selected, index_2022, factor):
    """Reform dict setting every selected parameter, and the September CPI
    index, to its 2022-23 value times ``factor`` for 2022 only."""
    period = f"{RULE_YEAR}-01-01.{RULE_YEAR}-12-31"
    reform = {name: {period: v["value_2022"] * factor}
              for name, v in selected.items()}
    reform[SEPTEMBER_CPI_INDEX] = {period: index_2022 * factor}
    return reform


def decile_means(values, w, dec):
    """Weighted means of each column of ``values`` (records x variants) by
    decile, with all households last: array of shape (11, variants)."""
    mass = np.bincount(dec, weights=w, minlength=10)
    tot = np.column_stack([np.bincount(dec, weights=w * v, minlength=10)
                           for v in values.T])
    return np.vstack([tot / mass[:, None], tot.sum(axis=0) / mass.sum()])


def bootstrap_decile_means(values, w, equiv, src, n_boot=N_BOOT, seed=SEED):
    """Clustered bootstrap of ``decile_means``: (n_boot, 11, variants).

    The design and the random draws are those of fig_extra.py: source survey
    households are drawn with replacement, every record of a drawn household
    enters once per draw, and deciles are re-ranked inside each resample.
    Records are put in income order once, so a resample only repeats them in
    place and needs no sort.  All variants share the same resamples.
    """
    n = len(w)
    if not len(src) == len(equiv) == len(values) == n:
        raise RuntimeError("source-household ids do not align with records")
    _, inverse = np.unique(src, return_inverse=True)
    n_src = int(inverse.max()) + 1
    order = np.argsort(equiv)
    cluster, w_s, v_s = inverse[order], w[order], values[order]
    rows = np.arange(n)
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, 11, values.shape[1]))
    for b in range(n_boot):
        times = np.bincount(rng.integers(0, n_src, n_src), minlength=n_src)
        idx = np.repeat(rows, times[cluster])
        wb = w_s[idx]
        cum = np.cumsum(wb)
        dec = np.minimum((cum / cum[-1] * 10).astype(int), 9)
        out[b] = decile_means(v_s[idx], wb, dec)
    return out


def exclude_synthetic_weights(w, synthetic):
    """Zero weight for synthetic records, the rest scaled to keep the
    household total (second_stage_energy.py --exclude-synthetic)."""
    if len(synthetic) != len(w):
        raise RuntimeError("synthetic flag does not align with records")
    kept = np.where(synthetic, 0.0, w)
    return kept * float(w.sum() / kept.sum())


def robustness(col_hh, lag_hh, lag_nine_hh, w, equiv, src, synthetic,
               n_boot=N_BOOT, seed=SEED):
    """The three robustness blocks, from household arrays: the 9.0 per cent
    variant, the bootstrap intervals and the synthetic-free variant."""
    labels = list(range(1, 11)) + ["all"]
    net = np.column_stack([col_hh - lag_hh, col_hh - lag_nine_hh])
    boot = bootstrap_decile_means(net, w, equiv, src, n_boot, seed)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)

    def rows(lag, weights):
        dec = deciles_of(equiv, weights)
        m = decile_means(np.column_stack([lag, col_hh, col_hh - lag]),
                         weights, dec)
        bn = np.bincount(dec, weights=weights * lag, minlength=10) / 1e9
        return [{"decile": d,
                 "lag_gbp_per_household": round(float(x[0]), 1),
                 "col_payments_gbp_per_household": round(float(x[1]), 1),
                 "col_minus_lag_gbp_per_household": round(float(x[2]), 1),
                 "lag_gbp_bn": round(float(b), 3)}
                for d, x, b in zip(labels, m, list(bn) + [bn.sum()])]

    def block(lag, weights):
        r = rows(lag, weights)
        return {"lag_cost_gbp_bn": round(weighted(lag, weights) / 1e9, 2),
                "by_decile": r[:10], "all_households": r[10],
                "net_negative_count": sum(
                    x["col_minus_lag_gbp_per_household"] < 0 for x in r[:10])}

    def interval(j):
        r = [{"decile": d,
              "col_minus_lag_lo_gbp_per_household": round(float(lo[i, j]), 1),
              "col_minus_lag_hi_gbp_per_household": round(float(hi[i, j]), 1)}
             for i, d in enumerate(labels)]
        return {"by_decile": r[:10], "all_households": r[10],
                "deciles_entirely_below_zero": sum(
                    x["col_minus_lag_hi_gbp_per_household"] < 0
                    for x in r[:10])}

    return {
        "april_2022_cpi_variant": {
            "counterfactual_uprating_pct": round(100 * APRIL_2022_CPI, 1),
            "parameter_factor": round(FACTOR_NINE, 6),
            **block(lag_nine_hh, w)},
        "col_minus_lag_bootstrap": {
            "resamples": n_boot, "seed": seed,
            "source_households": int(len(np.unique(src))),
            "interval_pct": 95,
            "central": interval(0), "april_2022_cpi_variant": interval(1),
            "note": "sampling intervals only (percentiles 2.5 and 97.5): "
                    "source survey households resampled with replacement and "
                    "deciles re-ranked in each resample, as in fig_extra.py; "
                    "imputation and calibration uncertainty not captured"},
        "exclude_synthetic": {
            "records_excluded": int(np.sum(synthetic)),
            "households_excluded_m": round(float(w[synthetic].sum()) / 1e6, 3),
            **block(lag_hh, exclude_synthetic_weights(w, synthetic)),
            "note": "10.1 per cent counterfactual; synthetic records at zero "
                    "weight, remaining weights scaled to keep the household "
                    "total, deciles re-ranked"},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deflate", action="store_true",
                    help="sensitivity: inputs deflated to 2022-23 levels")
    args = ap.parse_args()

    if not args.deflate:   # read first: a missing column fails before the runs
        from microcosm import source_household_ids
        src, synthetic = source_household_ids(), synthetic_mask()

    selected, excluded, metadata_only = lag_parameters()
    from policyengine_uk.system import system
    index_2022 = float(system.parameters.get_child(SEPTEMBER_CPI_INDEX)(
        f"{RULE_YEAR}-06-01"))

    hh_arrays = {}     # per-household benefit amounts of each run

    def totals(key, factor=None):
        reform_dict = build_reform(selected, index_2022, factor) \
            if factor else None
        # The baseline also holds inputs at the stage's rulebook year, for
        # the stage's decile ranking and energy shock (by-decile block).
        years = [RULE_YEAR] if reform_dict else [RULE_YEAR, P["sim_year"]]
        sim = load_sim(years, reform=reform_dict, deflate=args.deflate)
        w = np.asarray(sim.calculate("household_weight", RULE_YEAR))
        arrays = {v: np.asarray(sim.calculate(v, RULE_YEAR, map_to="household"))
                  for v in UPRATED_CASH + STATE_PENSION_PARTS
                  + ["household_benefits", "household_net_income"]}
        hh_arrays[key] = arrays
        if not reform_dict:
            hh_arrays["sim"], hh_arrays["w"] = sim, w
        out = {v: weighted(a, w) / 1e9 for v, a in arrays.items()}
        # The reform must have reached the rulebook the simulation uses.
        probe = "gov.dwp.universal_credit.standard_allowance.amount.SINGLE_OLD"
        out["_probe"] = float(sim.tax_benefit_system.parameters.get_child(probe)(
            f"{RULE_YEAR}-06-01"))
        return out

    def check_probe(run, factor):
        probe_ratio = run["_probe"] / base["_probe"]
        if abs(probe_ratio - factor) > 1e-6:
            raise RuntimeError(f"reform not applied: probe ratio {probe_ratio}")

    base = totals("base")
    cf = totals("cf", FACTOR)
    check_probe(cf, FACTOR)
    if not args.deflate:
        check_probe(totals("cf_nine", FACTOR_NINE), FACTOR_NINE)

    by = {}
    for v in UPRATED_CASH:
        d = cf[v] - base[v]
        by[v] = {"baseline_gbp_bn": round(base[v], 3),
                 "counterfactual_gbp_bn": round(cf[v], 3),
                 "change_gbp_bn": round(d, 3),
                 "change_pct": round(100 * d / base[v], 2) if base[v] else None}
    total = sum(cf[v] - base[v] for v in UPRATED_CASH)
    base_total = sum(base[v] for v in UPRATED_CASH)
    sp = cf["state_pension"] - base["state_pension"]
    pens = sum(cf[v] - base[v] for v in PENSIONER)
    unmoved = [v for v in UPRATED_CASH
               if base[v] > 0.05 and abs(cf[v] - base[v]) < 1e-3]
    addon = {v: round(base[v] * (FACTOR - 1), 3) for v in REPORTED_HELD
             if abs(cf[v] - base[v]) < 1e-3 * max(base[v], 1.0)}
    addon_total = sum(addon.values())
    addon_sp = addon.get("additional_state_pension", 0.0)
    res = {
        "provenance": release_pins(),
        "rule_year": RULE_YEAR,
        "inputs_deflated": bool(args.deflate),
        "applied_uprating_pct": 100 * APPLIED,
        "counterfactual_uprating_pct": 100 * COUNTERFACTUAL,
        "parameter_factor": round(FACTOR, 6),
        "parameters_changed": len(selected),
        "index_changed": {"parameter": SEPTEMBER_CPI_INDEX,
                          "value_2022": index_2022,
                          "counterfactual_2022": index_2022 * FACTOR,
                          "moves": "additional_state_pension"},
        "parameters": selected,
        "excluded_by_name": excluded,
        "model_cpi_metadata_but_not_3_1pct_in_2022": metadata_only,
        "selected_without_model_cpi_metadata": sorted(
            k for k, v in selected.items() if not v["model_metadata_cpi_uprated"]),
        "benefit_base_gbp_bn": round(base_total, 2),
        "lag_cost_gbp_bn": round(total, 2),
        "lag_cost_pct_of_base": round(100 * total / base_total, 2),
        "state_pension_gbp_bn": round(sp, 2),
        "non_state_pension_gbp_bn": round(total - sp, 2),
        "pensioner_benefits_gbp_bn": round(pens, 2),
        "working_age_and_other_gbp_bn": round(total - pens, 2),
        "household_benefits_change_gbp_bn": round(
            cf["household_benefits"] - base["household_benefits"], 2),
        "household_net_income_change_gbp_bn": round(
            cf["household_net_income"] - base["household_net_income"], 2),
        "benefits_that_did_not_move": unmoved,
        "state_pension_parts": {
            v: {"baseline_gbp_bn": round(base[v], 3),
                "change_gbp_bn": round(cf[v] - base[v], 3)}
            for v in STATE_PENSION_PARTS},
        "reported_amount_add_on": {
            "components_gbp_bn": addon,
            "total_gbp_bn": round(addon_total, 2),
            "lag_cost_with_add_on_gbp_bn": round(total + addon_total, 2),
            "state_pension_with_add_on_gbp_bn": round(sp + addon_sp, 2),
            "non_state_pension_with_add_on_gbp_bn": round(
                total - sp + addon_total - addon_sp, 2),
            "note": "not a rules result: reported-amount components the "
                    "parameter reform cannot reach, scaled mechanically by "
                    f"{100 * (FACTOR - 1):.2f}% with no taper or eligibility "
                    "response",
        },
        "by_benefit": by,
        "note": "pensioner = state pension + pension credit + attendance "
                "allowance; the remainder is working-age and child/disability "
                "benefits (housing benefit and disability benefits include "
                "some pensioner recipients).  The gross mechanical rise is "
                f"{100 * (FACTOR - 1):.2f}% of each uprated amount; "
                "means-tested awards rise by more than that in proportion "
                "because income is unchanged, and unmodelled-as-rules reported "
                "amounts do not move.",
    }
    # --- By equivalised-income decile ---------------------------------------
    sim0, w = hh_arrays["sim"], hh_arrays["w"]
    yr = P["sim_year"]
    equiv = np.asarray(sim0.calculate("equiv_hbai_household_net_income", yr))
    order = np.argsort(equiv)           # identical to second_stage_energy.py
    cum = np.cumsum(w[order])
    dec = np.zeros(len(equiv), dtype=int)
    dec[order] = np.minimum((cum / cum[-1] * 10).astype(int), 9)
    energy_raw = np.asarray(sim0.calculate("domestic_energy_consumption", yr))
    conv = energy_convention(sim0, w, energy_raw, yr)
    shock = energy_raw * conv["rebase"] * conv["counter_rise"]
    lag_hh = sum(hh_arrays["cf"][v] - hh_arrays["base"][v] for v in UPRATED_CASH)
    addon_hh = sum(hh_arrays["base"][v] * (FACTOR - 1) for v in addon)
    col_hh = sum(col_components(sim0))

    def drow(m, label):
        lag, add = wmean(lag_hh[m], w[m]), wmean(addon_hh[m], w[m])
        col_d, sh = wmean(col_hh[m], w[m]), wmean(shock[m], w[m])
        return {"decile": label,
                "lag_gbp_per_household": round(lag, 1),
                "lag_with_reported_add_on_gbp_per_household": round(lag + add, 1),
                "counterfactual_energy_shock_gbp_per_household": round(sh, 1),
                "lag_pct_of_energy_shock": round(100 * lag / sh, 1),
                "lag_with_add_on_pct_of_energy_shock": round(
                    100 * (lag + add) / sh, 1),
                "col_payments_gbp_per_household": round(col_d, 1),
                "col_minus_lag_gbp_per_household": round(col_d - lag, 1),
                "col_minus_lag_with_add_on_gbp_per_household": round(
                    col_d - lag - add, 1),
                "lag_gbp_bn": round(weighted(lag_hh[m], w[m]) / 1e9, 3)}

    res["by_decile"] = [drow(dec == d, d + 1) for d in range(10)]
    res["all_households"] = drow(np.ones_like(dec, dtype=bool), "all")
    res["by_decile_note"] = (
        "deciles of equivalised HBAI net income at the household stage's "
        f"rulebook year ({yr}), as in second_stage_energy.py; lag = change "
        "in the cash benefits per household under the 10.1 per cent "
        "counterfactual (rules-priced; the reported-amount add-on is shown "
        "separately); energy shock = counterfactual loss on the "
        f"{conv['name']} convention; Cost of Living Payments from the "
        "model's 2022-23 rules")
    if abs(sum(r["lag_gbp_bn"] for r in res["by_decile"]) - total) > 0.01:
        raise RuntimeError("decile lag costs do not add to the aggregate")

    # --- Robustness of payments minus shortfall (central run only) ----------
    if not args.deflate:
        point = decile_means((col_hh - lag_hh)[:, None], w, dec)[:, 0]
        for x, row in zip(point, res["by_decile"] + [res["all_households"]]):
            if abs(x - row["col_minus_lag_gbp_per_household"]) > 0.051:
                raise RuntimeError("bootstrap statistic does not reproduce "
                                   f"the central estimate: {row['decile']}")
        lag_nine_hh = sum(hh_arrays["cf_nine"][v] - hh_arrays["base"][v]
                          for v in UPRATED_CASH)
        res["robustness"] = robustness(col_hh, lag_hh, lag_nine_hh, w, equiv,
                                       src, synthetic)

    suffix = "_deflated" if args.deflate else ""
    (RESULTS_DIR / f"uprating_lag_reform{suffix}.json").write_text(
        json.dumps(res, indent=1))
    for k in ("parameters_changed", "benefit_base_gbp_bn", "lag_cost_gbp_bn",
              "lag_cost_pct_of_base", "state_pension_gbp_bn",
              "non_state_pension_gbp_bn", "pensioner_benefits_gbp_bn",
              "working_age_and_other_gbp_bn", "household_benefits_change_gbp_bn",
              "household_net_income_change_gbp_bn", "benefits_that_did_not_move",
              "state_pension_parts", "reported_amount_add_on"):
        print(k, res[k])
    for v, r in by.items():
        print(f"  {v:24s} {r['baseline_gbp_bn']:8.2f} -> "
              f"{r['counterfactual_gbp_bn']:8.2f}  {r['change_pct']}%")
    emit()


def robustness_macros(m, rob, words, tex) -> None:
    """Append the macros of the ``robustness`` JSON block to ``m``."""
    def add(k, v):
        m.append(f"\\newcommand{{\\SsLag{k}}}{{{v}}}")

    names = list(words) + ["All"]
    every = lambda b: b["by_decile"] + [b["all_households"]]  # noqa: E731
    boot = rob["col_minus_lag_bootstrap"]
    nine, nosyn = rob["april_2022_cpi_variant"], rob["exclude_synthetic"]

    def add_interval(prefix, block):
        for wd, x in zip(names, every(block)):
            add(f"{prefix}{wd}NetLo",
                tex(x["col_minus_lag_lo_gbp_per_household"]))
            add(f"{prefix}{wd}NetHi",
                tex(x["col_minus_lag_hi_gbp_per_household"]))
        add(f"{prefix}IntervalNegativeCount",
            str(block["deciles_entirely_below_zero"]))

    add_interval("Dec", boot["central"])
    for wd, x in zip(names, every(nine)):
        add(f"Nine{wd}Gbp", tex(x["lag_gbp_per_household"]))
        add(f"Nine{wd}NetGbp", tex(x["col_minus_lag_gbp_per_household"]))
    add_interval("Nine", boot["april_2022_cpi_variant"])
    add("NineNetNegativeCount", str(nine["net_negative_count"]))
    add("NineBn", f"{nine['lag_cost_gbp_bn']:,.1f}")
    for wd, x in zip(names, every(nosyn)):
        add(f"NoSyn{wd}NetGbp", tex(x["col_minus_lag_gbp_per_household"]))
    add("NoSynNetNegativeCount", str(nosyn["net_negative_count"]))
    add("NoSynBn", f"{nosyn['lag_cost_gbp_bn']:,.1f}")
    add("NoSynAllGbp", tex(nosyn["all_households"]["lag_gbp_per_household"]))
    add("NoSynAllColGbp",
        tex(nosyn["all_households"]["col_payments_gbp_per_household"]))


def emit() -> None:
    """Macros from the central (and, if present, deflated) JSON."""
    central = RESULTS_DIR / "uprating_lag_reform.json"
    if not central.exists():
        return
    r = json.loads(central.read_text())
    m = ["% generated by uprating_lag_reform.py -- do not edit by hand."]

    def add(k, v):
        m.append(f"\\newcommand{{\\SsLagReform{k}}}{{{v}}}")

    add("Bn", f"{r['lag_cost_gbp_bn']:,.1f}")
    # from the amounts: the stored percentage is already rounded once
    add("PctOfBase", f"{100 * r['lag_cost_gbp_bn'] / r['benefit_base_gbp_bn']:.1f}")
    add("BaseBn", f"{r['benefit_base_gbp_bn']:,.1f}")
    add("StatePensionBn", f"{r['state_pension_gbp_bn']:,.1f}")
    add("NonStatePensionBn", f"{r['non_state_pension_gbp_bn']:,.1f}")
    add("PensionerBn", f"{r['pensioner_benefits_gbp_bn']:,.1f}")
    add("WorkingAgeBn", f"{r['working_age_and_other_gbp_bn']:,.1f}")
    add("NetIncomeBn", f"{r['household_net_income_change_gbp_bn']:,.1f}")
    add("Parameters", f"{r['parameters_changed']}")
    add("ParameterFactorPct", f"{100 * (r['parameter_factor'] - 1):.1f}")
    by = r["by_benefit"]
    for key, tag in (("universal_credit", "UcBn"), ("pension_credit", "PcBn"),
                     ("child_benefit", "ChbBn"), ("housing_benefit", "HbBn"),
                     ("tax_credits", "TcBn")):
        add(tag, f"{round(by[key]['change_gbp_bn'], 1) + 0.0:,.1f}")
    add("DisabilityCarerBn", f"{sum(by[k]['change_gbp_bn'] for k in ('pip', 'dla', 'attendance_allowance', 'carers_allowance')):,.1f}")
    ao = r["reported_amount_add_on"]
    add("ReportedAddOnBn", f"{ao['total_gbp_bn']:,.1f}")
    add("WithReportedBn", f"{ao['lag_cost_with_add_on_gbp_bn']:,.1f}")
    add("WithReportedStatePensionBn", f"{ao['state_pension_with_add_on_gbp_bn']:,.1f}")
    add("WithReportedNonStatePensionBn",
        f"{ao['non_state_pension_with_add_on_gbp_bn']:,.1f}")
    # Flat multiplication on the reform's own base and factor: the upper
    # bound tapers and caps pull the parameters-only reform below.
    add("FlatBn", f"{r['benefit_base_gbp_bn'] * (r['parameter_factor'] - 1):,.1f}")
    vin = RESULTS_DIR / "generated_vintage.tex"
    if vin.exists():
        import re
        hit = re.search(r"\\SsVinLagCostBn\}\{([\d.,]+)\}", vin.read_text())
        if hit:
            old = float(hit.group(1).replace(",", ""))
            add("VsVintagePct", f"{100 * (r['lag_cost_gbp_bn'] / old - 1):.0f}")
            add("WithReportedVsVintagePct",
                f"{100 * (ao['lag_cost_with_add_on_gbp_bn'] / old - 1):.0f}")
    # By decile: SsLagDec<Word><Quantity>, and the table.
    words = ("One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight",
             "Nine", "Ten")

    def tex(x, fmt=",.0f"):
        return f"$-${abs(x):{fmt}}" if x < 0 else f"{x:{fmt}}"

    def addd(k, v):
        m.append(f"\\newcommand{{\\SsLagDec{k}}}{{{v}}}")

    rows = r.get("by_decile", [])
    for row, wd in zip(rows, words):
        addd(f"{wd}Gbp", tex(row["lag_gbp_per_household"]))
        addd(f"{wd}PctOfShock", tex(row["lag_pct_of_energy_shock"], ".1f"))
        addd(f"{wd}ColGbp", tex(row["col_payments_gbp_per_household"]))
        addd(f"{wd}NetGbp", tex(row["col_minus_lag_gbp_per_household"]))
        addd(f"{wd}WithReportedGbp",
             tex(row["lag_with_reported_add_on_gbp_per_household"]))
    if rows:
        a = r["all_households"]
        addd("AllGbp", tex(a["lag_gbp_per_household"]))
        addd("AllPctOfShock", tex(a["lag_pct_of_energy_shock"], ".1f"))
        addd("AllColGbp", tex(a["col_payments_gbp_per_household"]))
        addd("AllNetGbp", tex(a["col_minus_lag_gbp_per_household"]))
        nets = [x["col_minus_lag_gbp_per_household"] for x in rows]
        addd("NetNegativeCount", str(sum(n < 0 for n in nets)))
        addd("BottomHalfSharePct", f"{100 * sum(x['lag_gbp_bn'] for x in rows[:5]) / sum(x['lag_gbp_bn'] for x in rows):.0f}")
        rob = r.get("robustness")
        if rob:
            robustness_macros(m, rob, words, tex)
        t = ["% generated by uprating_lag_reform.py -- do not edit by hand.",
             "\\begin{tabular}{lrrrr}", "\\toprule",
             "Decile & Shortfall (\\pounds) & \\% of energy shock & "
             "CoL payments (\\pounds) & CoL $-$ shortfall (\\pounds) \\\\",
             "\\midrule"]
        for x in rows + [a]:
            lab = "All households" if x["decile"] == "all" else str(x["decile"])
            if x["decile"] == "all":
                t.append("\\midrule")
            t.append(f"{lab} & {tex(x['lag_gbp_per_household'])} & "
                     f"{tex(x['lag_pct_of_energy_shock'], '.1f')} & "
                     f"{tex(x['col_payments_gbp_per_household'])} & "
                     f"{tex(x['col_minus_lag_gbp_per_household'])} \\\\")
        t += ["\\bottomrule", "\\end{tabular}"]
        tp = RESULTS_DIR / "table_lagdecile.tex"
        tp.write_text("\n".join(t) + "\n")
        shutil.copy(tp, PAPER_DIR / "table_lagdecile.tex")
    defl = RESULTS_DIR / "uprating_lag_reform_deflated.json"
    if defl.exists():
        d = json.loads(defl.read_text())
        add("DeflBn", f"{d['lag_cost_gbp_bn']:,.1f}")
        add("DeflWithReportedBn",
            f"{d['reported_amount_add_on']['lag_cost_with_add_on_gbp_bn']:,.1f}")
        add("DeflBaseBn", f"{d['benefit_base_gbp_bn']:,.1f}")
    path = RESULTS_DIR / "generated_lagreform.tex"
    path.write_text("\n".join(m) + "\n")
    shutil.copy(path, PAPER_DIR / "generated_lagreform.tex")
    print("wrote", path)


if __name__ == "__main__":
    main()
