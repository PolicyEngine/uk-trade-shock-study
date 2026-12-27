"""Three referee-round additions to the energy second stage.

1. fig_decomp.pdf  -- additive decile decomposition of the counterfactual
   shock into the part households bore (realised burden) and what each
   discretionary instrument returned (EPG, EBSS, Council Tax energy
   rebate, cost-of-living payments),
   in pounds a year, with bootstrap intervals on the borne component.
2. fig_paths.pdf   -- three shock paths by decile as a share of spending:
   gross counterfactual, realised, and cash-outlay (the gross
   counterfactual scaled by the observed demand response -- the same
   convention as the first pass).
3. Household-bootstrap (sampling) intervals on the headline second-stage
   quantities, emitted as macros.  These are SAMPLING intervals over the
   survey base only: imputation (donor-model) uncertainty is not
   captured and is flagged in the manuscript.

Run:  python fig_extra.py   (certified Microcosm UK via policyengine.py)
"""

import argparse
import json

import numpy as np

from second_stage_energy import P, load_sim, col_components, ctr_rebate, energy_convention, weighted, wmean, wquantile, variance_split
from second_stage_energy import RESULTS_DIR, PAPER_DIR

                           # MsEnergyCashOutlayScalePct (incidence.py computes
                           # 0.769) and is applied to the gross counterfactual,
                           # the same convention as the first pass
N_BOOT = 999
SEED = 0


def deciles_of(equiv_income, w):
    order = np.argsort(equiv_income)
    cw = np.cumsum(w[order])
    dec = np.zeros(len(equiv_income), dtype=int)
    dec[order] = np.minimum((cw / cw[-1] * 10).astype(int), 9)
    return dec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None,
                    help="ignored; data come from the certified Microcosm UK build")
    args = ap.parse_args()

    yr = P["sim_year"]
    sim = load_sim()

    def hh(name):
        return np.asarray(sim.calculate(name, yr, map_to="household"))

    w = np.asarray(sim.calculate("household_weight", yr))
    energy_raw = np.asarray(sim.calculate("domestic_energy_consumption", yr))
    equiv_income = np.asarray(sim.calculate("equiv_hbai_household_net_income", yr))
    total_spend = np.asarray(sim.calculate("consumption", yr)) * (
        P["ons_total_spend_yr"] / wmean(np.asarray(sim.calculate("consumption", yr)), w))
    dec = deciles_of(equiv_income, w)

    # Central price-path convention (second_stage_energy.energy_convention).
    conv = energy_convention(sim, w, energy_raw, yr)
    rebase = conv["rebase"]
    energy = energy_raw * rebase
    counter_rise = conv["counter_rise"]
    realised_rise = conv["realised_rise"]
    dE_counter = energy * counter_rise
    dE_realised = energy * realised_rise
    epg = dE_counter - dE_realised

    ebss = np.full_like(energy, P["ebss_per_household"])
    means_tested_amt = sum(hh(v) for v in
                           ["universal_credit", "pension_credit", "tax_credits",
                            "income_support", "housing_benefit", "jsa_income",
                            "esa_income"])
    col = sum(col_components(sim))
    ctr = ctr_rebate(sim)

    # --- Per-decile means (point estimates) --------------------------------
    def dmeans(x):
        return np.array([wmean(x[dec == d], w[dec == d]) for d in range(10)])

    m_counter, m_real, m_epg = dmeans(dE_counter), dmeans(dE_realised), dmeans(epg)
    m_ebss, m_ctr, m_col = dmeans(ebss), dmeans(ctr), dmeans(col)
    net_borne = m_counter - m_epg - m_ebss - m_ctr - m_col   # negative = net gain

    spend = np.array([weighted(total_spend[dec == d], w[dec == d]) /
                      weighted(w[dec == d] * 0 + 1, w[dec == d]) for d in range(10)])
    pct = lambda x: 100 * np.array(
        [weighted(x[dec == d], w[dec == d]) / weighted(total_spend[dec == d],
                                                       w[dec == d])
         for d in range(10)])
    p_gross, p_real = pct(dE_counter), pct(dE_realised)
    # Cash-outlay path: the observed demand response applied to the realised
    # path, scale read from the decile-table results (no copied constant).
    _co = json.loads((RESULTS_DIR / "results.json").read_text())["derived"]["energy_cash_outlay"]
    p_cash = p_real * _co["burden_scale_vs_fixed_basket"]

    # --- Household bootstrap (sampling only) -------------------------------
    rng = np.random.default_rng(SEED)
    n = len(w)
    # Resample SOURCE survey households (Microcosm clones each into several
    # records), so intervals reflect the survey's sampling, not record count.
    from microcosm import source_household_ids
    src = source_household_ids()
    if len(src) != n:
        raise RuntimeError("source-household ids do not align with records")
    _, inverse = np.unique(src, return_inverse=True)
    members = np.split(np.argsort(inverse, kind="stable"),
                       np.cumsum(np.bincount(inverse))[:-1])
    n_src = len(members)
    boot_net, boot_within, boot_d1cushion, boot_rate = [], [], [], []
    flat = ebss + ctr + col
    mean_energy = wmean(energy, w)
    spend_share = dE_realised / np.maximum(total_spend, 1)
    for _ in range(N_BOOT):
        idx = np.concatenate([members[j] for j in rng.integers(0, n_src, n_src)])
        wb = w[idx]
        db = deciles_of(equiv_income[idx], wb)
        # The rebase sets the weighted mean bill to the published 2021-22
        # cap, so it is recomputed on each resample.  It scales the shock and
        # the Guarantee; the flat payments do not move with it.
        k = mean_energy / wmean(energy[idx], wb)
        dc, dsc = dE_counter[idx] * k, epg[idx] * k + flat[idx]
        boot_rate.append(100 * weighted(dsc, wb) / weighted(dc, wb))
        m1 = db == 0
        boot_d1cushion.append(100 * weighted(dsc[m1], wb[m1]) /
                              weighted(dc[m1], wb[m1]))
        boot_net.append([wmean((dc - dsc)[db == d], wb[db == d])
                         for d in range(10)])
        ss = spend_share[idx]
        lo, hi = wquantile(ss, wb, 0.01), wquantile(ss, wb, 0.99)
        t = (ss >= lo) & (ss <= hi)
        b, wi = variance_split(ss[t], wb[t], db[t])
        boot_within.append(wi)
    boot_net = np.array(boot_net)
    ci = lambda a: (np.percentile(a, 2.5, axis=0), np.percentile(a, 97.5, axis=0))
    net_lo, net_hi = ci(boot_net)
    within_lo, within_hi = np.percentile(boot_within, [2.5, 97.5])
    d1_lo, d1_hi = np.percentile(boot_d1cushion, [2.5, 97.5])
    rate_lo, rate_hi = np.percentile(boot_rate, [2.5, 97.5])

    # NOTE: an earlier version computed "2022-rules" benefit aggregates by
    # calculating at period 2022 on the raw dataset. The enhanced FRS is
    # single-period (2023), so those calculations ran on empty income
    # inputs and were meaningless; they are removed. The genuine
    # rulebook-vintage run lives in vintage_and_tca.py, which copies every
    # input column to the 2022 period first.

    # --- Macros ------------------------------------------------------------
    with open(RESULTS_DIR / "generated_extra.tex", "w") as f:
        f.write("% generated by fig_extra.py -- do not edit by hand.\n")
        f.write(f"\\newcommand{{\\SsBootReps}}{{{N_BOOT}}}\n")
        names = ["One","Two","Three","Four","Five"]
        for i, nm in enumerate(names):
            f.write(f"\\newcommand{{\\SsNetLoDec{nm}}}{{{net_lo[i]:,.0f}}}\n")
            f.write(f"\\newcommand{{\\SsNetHiDec{nm}}}{{{net_hi[i]:,.0f}}}\n")
        for k, v in [("SsWithinLo", within_lo), ("SsWithinHi", within_hi),
                     ("SsRateLo", rate_lo), ("SsRateHi", rate_hi),
                     ("SsCushionDecOneLo", d1_lo), ("SsCushionDecOneHi", d1_hi)]:
            f.write(f"\\newcommand{{\\{k}}}{{{v:.1f}}}\n")

    # --- Figures -----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from make_figures import apply_style, save, note, WIDTH, BLUE, TEAL, BLUE_LIGHT, INK
    import shutil

    GREY = "#808080"
    x = np.arange(1, 11)
    apply_style()

    # 1. Decomposition.
    fig, ax = plt.subplots(figsize=(WIDTH, 5.8))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.97, bottom=0.40)
    borne = np.maximum(net_borne, 0)
    over = np.minimum(net_borne, 0)
    ax.bar(x, borne, color=BLUE, label="Borne by the household", zorder=3)
    ax.bar(x, m_epg, bottom=borne, color=BLUE_LIGHT,
           label="Absorbed: Energy Price Guarantee", zorder=3)
    ax.bar(x, m_ebss, bottom=borne + m_epg, color=TEAL,
           label="Returned: Energy Bills Support Scheme", zorder=3)
    ax.bar(x, m_ctr, bottom=borne + m_epg + m_ebss, color=TEAL, hatch="...",
           edgecolor="white", linewidth=0,
           label="Returned: Council Tax energy rebate", zorder=3)
    ax.bar(x, m_col, bottom=borne + m_epg + m_ebss + m_ctr, color=TEAL, hatch="///",
           edgecolor="white", linewidth=0, label="Returned: Cost of Living Payments",
           zorder=3)
    if (over < 0).any():  # only label a net gain when one occurs
        ax.bar(x, over, color=TEAL, hatch="xxx", edgecolor="white", linewidth=0,
               label="Over-compensation (net gain)", zorder=3)
    ax.errorbar(x, net_borne, yerr=[net_borne - net_lo, net_hi - net_borne],
                fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.5, zorder=4,
                label="95% sampling interval, net position")
    ax.plot(x, m_counter, color=INK, lw=1.2, marker="o", ms=4, ls="--",
            label="Counterfactual shock", zorder=5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x)
    ax.set_xlabel("Equivalised disposable income decile")
    ax.set_ylabel("£ per household per year")
    ax.legend(fontsize=8, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.14), frameon=False)
    save(fig, "fig_decomp.pdf")

    # 2. Paths.
    fig, ax = plt.subplots(figsize=(WIDTH, 4.2))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.89, bottom=0.28)
    ax.plot(x, p_gross, color=BLUE, ls="--", marker="o", mfc="white",
            label="Gross counterfactual (no policy)")
    ax.plot(x, p_real, color=BLUE, ls="-", marker="o",
            label="Realised path (Guarantee in force)")
    ax.plot(x, p_cash, color=GREY, ls=":", marker="s", mfc="white",
            label="Cash outlay (realised × observed demand response)")
    ax.set_xticks(x)
    ax.set_xlabel("Equivalised disposable income decile")
    ax.set_ylabel("% of household expenditure")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=2, frameon=False)
    save(fig, "fig_paths.pdf")

    import shutil
    shutil.copy(str(RESULTS_DIR / "generated_extra.tex"), str(PAPER_DIR / "generated_extra.tex"))

    print(json.dumps({"within_ci": [round(within_lo, 1), round(within_hi, 1)],
                      "rate_ci": [round(rate_lo, 1), round(rate_hi, 1)],
                      "d1_cushion_ci": [round(d1_lo, 1), round(d1_hi, 1)]}))


if __name__ == "__main__":
    main()
