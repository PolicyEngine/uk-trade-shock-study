"""Sector-level tariff exposure: tariff schedule x US-export intensity by SIC.

The shock enters through PRIMITIVES. A US tariff rate per SIC 2007 division
(the 2025 schedule, with and without the Economic Prosperity Deal) is combined
with the division's US-export intensity (US goods exports as a share of
division turnover — HMRC trade-by-SIC divided by ONS ABS turnover; the
packaged CSV is a frozen real-data build documented in
``tariff_pipeline/data/input_manifest.json``) and an export-demand calibration to produce a
per-division earnings-shock size:

    earnings_shock_j = elasticity * tariff_j * us_export_share_j
                       * wage_bill_incidence

- ``elasticity`` is a scenario parameter for the proportional export-demand
  fall per unit tariff. It is not estimated by this project.
- ``wage_bill_incidence`` is the assumed share of that exposure assigned to
  employee earnings. The legacy ``passthrough`` name remains as an API alias.

Employment is an OUTCOME of the derived shock (via the adjustment-margin
families in shocks.py), not a free input.

Tariff schedule (institutional detail, Commons Library CBP-10240; BEIS
Committee EPD report):
- 10% baseline on UK goods from April 2025;
- autos (SIC 29): 25%, reduced to 10% under the EPD on a 100,000-vehicle
  quota (8 May 2025; 25% above quota) — the EPD rate here is a quota-blended
  effective rate;
- steel (SIC 24): 25% in both schedules. Proclamation 10896 set 25% from
  12 March 2025; the proclamation of 3 June 2025 that raised the general rate
  to 50% kept UK articles at 25% (clause 7,
  https://www.whitehouse.gov/presidential-actions/2025/06/adjusting-imports-of-aluminum-and-steel-into-the-united-states/).
  The EPD's steel quota is prospective only: Executive Order 14309 sec. 4
  leaves it to be established "at a future time". CAVEAT: ~80% of UK steel
  exports go to the EU (UK Steel), so the steel cell is more exposed to
  EU/UK safeguards than to US tariffs — flag in the paper, not in the code.
- pharmaceuticals (SIC 21) and refined petroleum (SIC 19): 0% in BOTH
  schedules. Executive Order 14257 of 2 April 2025, sec. 3(b)(iv), exempts
  from the 10% baseline the "products enumerated in Annex II to this order,
  including copper, pharmaceuticals, semiconductors, lumber articles, certain
  critical minerals, and energy and energy products" (90 FR 15041,
  https://www.govinfo.gov/content/pkg/FR-2025-04-07/html/2025-06063.htm).
  Annex II lists the medicament, vaccine and blood-product subheadings of
  HTSUS 3001-3006, most drug substances of chapter 29, and the coke and
  petroleum products of chapter 27
  (https://www.whitehouse.gov/wp-content/uploads/2025/04/Annex-II.pdf). In
  December 2025 the US confirmed 0% on UK pharmaceuticals for at least three
  years
  (https://www.gov.uk/government/news/landmark-uk-us-pharmaceuticals-deal-to-safeguard-medicines-access-and-drive-vital-investmentfor-uk-patients-and-businesses),
  paid for through VPAG/NHS pricing — a fiscal/pricing channel, not an
  employment channel.
- aerospace (SIC 30, other transport equipment): 10% before the deal, 0%
  under ``epd``: Executive Order 14309 sec. 3 lifts the baseline and metals
  tariffs from UK products under the WTO Agreement on Trade in Civil Aircraft
  (https://www.govinfo.gov/content/pkg/DCPD-202500699/html/DCPD-202500699.htm).
  CAVEAT: SIC 30 is not all civil aircraft (it includes ships, rail and
  military vehicles), so 0% overstates the relief.

``full_tariff_pharma`` is the earlier schedule: pharma and petroleum at 10%.
It is kept so that the correction can be quantified.

Autos: Proclamation 10908 (25% from 3 April 2025) and Executive Order 14309
sec. 2 (100,000 vehicles at 10% all-in).

KNOWN SIMPLIFICATION: Annex II also exempts parts of SIC 16, 18, 20, 24 and
26; a division-level rate cannot show that, and those divisions keep theirs.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

BASELINE_TARIFF = 0.10
AUTO_SIC = 29
STEEL_SIC = 24
PHARMA_SIC = 21
PETROLEUM_SIC = 19
AEROSPACE_SIC = 30
#: Divisions outside the 10% baseline (Executive Order 14257, Annex II).
ANNEX_II_EXEMPT_SICS = (PETROLEUM_SIC, PHARMA_SIC)

#: EPD auto quota: 100,000 vehicles at 10%, 25% above. SMMT: 2024 US exports
#: ~102k units, so the quota bites only marginally. This static scenario uses
#: the in-quota 10%; realised above-quota volumes are outside the frozen input.
EPD_AUTO_EFFECTIVE_RATE = 0.10
#: Share of the 25% steel rate relieved by the EPD. Zero: the quota was only
#: provided for (Executive Order 14309 sec. 4), and the UK rate stayed at 25%.
EPD_STEEL_RELIEF_SHARE = 0.0

#: Scenario anchors, not estimated coefficients. 0.4 reproduces the lower OBR
#: export-demand anchor highlighted by the audit; 1.0 is the neutral central
#: stress; 2.0 preserves the former April-outturn calibration as a high case;
#: and 3.0 is a severe tail sensitivity.
ELASTICITY_SCENARIOS = {
    "obr_low": 0.4,
    "central": 1.0,
    "former_april_high": 2.0,
    "severe": 3.0,
}
DEFAULT_ELASTICITY = ELASTICITY_SCENARIOS["central"]
DEFAULT_WAGE_BILL_INCIDENCE = 1.0
# Backwards-compatible alias for scripts and third-party imports.
DEFAULT_PASSTHROUGH = DEFAULT_WAGE_BILL_INCIDENCE

#: ``full_tariff_pharma`` is the earlier schedule: pharma and petroleum at 10%.
TARIFF_SCENARIOS = ("full_tariff", "full_tariff_pharma", "epd")

#: The MEASURED scenario replaces elasticity x tariff with the realised
#: per-division export fall (HMRC OTS outturn, May 2025 - Feb 2026 vs the
#: 2023-24 two-year same-month baseline; analysis/build_measured_shocks.py):
#:     s_j^measured = max(realised_export_fall_j, 0) x us_export_share_j
#: No elasticity and no tariff rate enter - the outturn IS the demand
#: response, EPD mitigation included - so this family has a single scenario.
#: Divisions whose US exports rose take a zero shock.
MEASURED_SCENARIO = "measured"

US_EXPORT_INTENSITY_CSV = "us_export_intensity_by_sic.csv"
MEASURED_EXPORT_FALLS_CSV = "measured_export_falls_by_sic.csv"


def tariff_rates(scenario: str) -> pd.Series:
    """US tariff rate per SIC division for a tariff scenario.

    ``full_tariff``: the pre-EPD schedule (10% baseline, 25% autos and steel,
    pharma and petroleum exempt: Executive Order 14257 sec. 3(b)(iv), Annex II,
    https://www.govinfo.gov/content/pkg/FR-2025-04-07/html/2025-06063.htm).
    ``full_tariff_pharma``: the earlier schedule, pharma and petroleum at 10%.
    ``epd``: deal-mitigated (autos at the quota rate, aerospace, pharma and
    petroleum exempt, steel still at 25%).
    Returns a Series over the divisions in the packaged intensity table.
    """
    if scenario not in TARIFF_SCENARIOS:
        raise ValueError(f"unknown tariff scenario {scenario!r}; use one of {TARIFF_SCENARIOS}")
    divisions = load_us_export_intensity().index
    rates = pd.Series(BASELINE_TARIFF, index=divisions, dtype=float)
    if scenario in ("full_tariff", "full_tariff_pharma"):
        rates.loc[AUTO_SIC] = 0.25
        rates.loc[STEEL_SIC] = 0.25
        if scenario == "full_tariff":
            rates.loc[list(ANNEX_II_EXEMPT_SICS)] = 0.0
    else:  # epd
        rates.loc[AUTO_SIC] = EPD_AUTO_EFFECTIVE_RATE
        rates.loc[STEEL_SIC] = 0.25 * (1.0 - EPD_STEEL_RELIEF_SHARE)
        rates.loc[AEROSPACE_SIC] = 0.0
        rates.loc[list(ANNEX_II_EXEMPT_SICS)] = 0.0
    return rates


def load_us_export_intensity() -> pd.DataFrame:
    """Load the frozen HMRC/ONS US-export-intensity build by SIC division."""
    path = resources.files("uk_trade_shock_study") / "data" / US_EXPORT_INTENSITY_CSV
    table = pd.read_csv(str(path), comment="#")
    table = table.set_index("sic_division")
    if (table["us_export_share"] < 0).any() or (table["us_export_share"] > 1).any():
        raise ValueError("us_export_share must lie in [0, 1]")
    return table


def load_measured_export_falls() -> pd.Series:
    """Realised per-division export falls (fractions; may be negative).

    Written by analysis/build_measured_shocks.py from the HMRC OTS monthly
    outturn; see that script for the window and baseline choices.
    """
    path = resources.files("uk_trade_shock_study") / "data" / MEASURED_EXPORT_FALLS_CSV
    table = pd.read_csv(str(path), comment="#").set_index("sic_division")
    return table["export_fall"]


def sector_earnings_shocks(
    scenario: str,
    elasticity: float = DEFAULT_ELASTICITY,
    passthrough: float | None = None,
    intensity: pd.DataFrame | None = None,
    export_falls: pd.Series | None = None,
    *,
    wage_bill_incidence: float | None = None,
) -> pd.Series:
    """Per-SIC-division earnings-shock size (fraction of the sector wage bill).

    shock_j = elasticity * tariff_j * us_export_share_j * passthrough,
    clipped to [0, 1].

    For ``scenario == "measured"`` the elasticity-tariff product is replaced
    by the realised export fall (see MEASURED_SCENARIO):
    shock_j = max(realised_fall_j, 0) * us_export_share_j * passthrough.
    ``export_falls`` allows supplying the per-division falls externally
    (fractions, indexed by SIC division); by default the packaged outturn
    CSV is used.
    """
    if passthrough is not None and wage_bill_incidence is not None:
        raise ValueError("use wage_bill_incidence or legacy passthrough, not both")
    incidence = (
        wage_bill_incidence
        if wage_bill_incidence is not None
        else DEFAULT_WAGE_BILL_INCIDENCE if passthrough is None else passthrough
    )
    if incidence < 0:
        raise ValueError("wage_bill_incidence must be non-negative")
    if intensity is None:
        intensity = load_us_export_intensity()
    if scenario == MEASURED_SCENARIO:
        if export_falls is None:
            export_falls = load_measured_export_falls()
        falls = export_falls.reindex(intensity.index).fillna(0.0).clip(lower=0.0)
        shock = falls * intensity["us_export_share"] * incidence
    else:
        rates = tariff_rates(scenario).reindex(intensity.index).fillna(BASELINE_TARIFF)
        shock = elasticity * rates * intensity["us_export_share"] * incidence
    return shock.clip(0.0, 1.0).rename("earnings_shock")


def simulation_sic_division(sim, period: int) -> np.ndarray:
    """Person-level SIC 2007 division straight from the simulation/h5.

    The survey data carry ``sic_industry_division`` (a
    registered policyengine-uk variable; 2-digit SIC 2007 division, 0 =
    unknown/not applicable). This is the PRIMARY SIC source; the adult.tab
    join below (load_frs_adult_sic/attach_sic_division) is retained only as a
    documented fallback for h5 builds without the column. Division 0 is
    returned as NaN, so those persons take a zero shock (not exposed).
    """
    codes = sim.calculate("sic_industry_division", period=period, map_to="person").values
    codes = np.asarray(codes, dtype=float)
    return np.where(codes > 0, codes, np.nan)


def load_frs_adult_sic(adult_tab_path: str | Path) -> pd.Series:
    """SIC 2007 division keyed by ``SERNUM*1000 + PERSON`` from FRS adult.tab.

    Mirrors uk-ai-study's SOC join (person_id = SERNUM*1000 + PERSON, the
    current policyengine-uk-data convention). The frozen build reads SIC from
    the h5; this legacy fallback accepts the two documented adult.tab column
    candidates, ``SIC`` and ``INDINC``. Values outside known divisions become
    NaN.
    """
    adult = pd.read_csv(adult_tab_path, sep="\t")
    column = next((c for c in ("SIC", "INDINC") if c in adult.columns), None)
    if column is None:
        raise ValueError(
            "adult.tab has no recognised industry column (looked for SIC, "
            "INDINC); inspect the file and update load_frs_adult_sic."
        )
    keys = adult["SERNUM"].astype("int64") * 1000 + adult["PERSON"].astype("int64")
    if keys.duplicated().any():
        raise ValueError("adult.tab has duplicated SERNUM/PERSON keys.")
    sic = pd.to_numeric(adult[column], errors="coerce")
    sic = sic.where((sic >= 1) & (sic <= 99))
    return pd.Series(sic.to_numpy(), index=keys.to_numpy(), name="sic_division")


def attach_sic_division(
    person_ids: np.ndarray | pd.Series,
    adult_tab_path: str | Path,
) -> np.ndarray:
    """FRS SIC 2007 division (NaN for children/no-industry) per person."""
    lookup = load_frs_adult_sic(adult_tab_path)
    ids = pd.to_numeric(pd.Series(np.asarray(person_ids)), errors="raise").astype("int64")
    return ids.map(lookup).to_numpy(dtype=float)


def person_earnings_shock(
    sic_division: np.ndarray | pd.Series,
    scenario: str,
    elasticity: float = DEFAULT_ELASTICITY,
    passthrough: float | None = None,
    export_falls: pd.Series | None = None,
    *,
    wage_bill_incidence: float | None = None,
) -> np.ndarray:
    """Per-person earnings-shock size from SIC division codes.

    Divisions absent from the intensity table (services, unmatched, NaN)
    take a ZERO shock: only US-goods-exporting sectors are exposed.
    """
    shocks = sector_earnings_shocks(
        scenario,
        elasticity,
        passthrough,
        export_falls=export_falls,
        wage_bill_incidence=wage_bill_incidence,
    )
    codes = pd.to_numeric(pd.Series(np.asarray(sic_division)), errors="coerce")
    return codes.map(shocks).fillna(0.0).to_numpy(dtype=float)
