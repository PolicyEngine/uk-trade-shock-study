# Who pays for trade shocks?

**Distributional incidence and fiscal cushioning of UK trade events,
2021–2026, through PolicyEngine UK.**

The paper (`paper/main.pdf`) traces four UK trade events (the EU customs
border, the 2022 energy price surge, the 2025 US tariffs and the India
agreement) to households. Every microsimulation runs on policyengine.py
6.31.4 (policyengine-uk 3.11.1) with the certified Microcosm UK 2024-25
dataset.

## Layout

```
uk_trade_shock_study/   household and decile-table pipeline
  microcosm.py            certified Microcosm UK loader (policyengine.py)
  incidence.py            decile-table incidence from public data
  second_stage_energy.py  energy episode on Microcosm UK households
  household_cushion.py    support against cost household by household
  vintage_and_tca.py      policy-vintage run + TCA food on households
  uprating_lag_reform.py  parameters-only uprating-lag costing
  deflated_inputs.py      deflated-input robustness
  grid_energy.py          rebase x stack grid, price paths, seasonality
  energy_referee_checks.py  grid extremes, Council Tax rebate, CoL outturn
  ceta_second_stage.py    UK-India agreement on households
  rank_robustness.py      decile-ranking robustness
  mpc_welfare.py          MPC-weighted demand + Atkinson welfare
  lcfs_validation.py      within-decile spread against the LCFS (aggregates)
  fig_extra.py, fig_grid.py, make_figures.py, make_within_decile.py  figures
tariff_pipeline/        US-tariff earnings scenario (exposure, shocks,
                        exact-expectation displacement, runner)
analysis/               tariff runs and macro emitters (run_scenarios.py,
                        ashe_validation.py, sensitivity_duration_takeup.py,
                        emit_e3_*.py, emit_data_macros.py, validate_manifest.py)
data/raw/               pinned public inputs (SHA256-verified)
results/                pipeline outputs and generated macros
paper/                  the manuscript; every model result is a generated macro
tests/                  pipeline, macro and manifest checks
NOTES.md                replication notes, conventions, dataset hashes
```

Cited external figures (cap levels, uprating rates, payment amounts) and
short verbal summaries of results are typed by hand;
`tests/test_verbal_claims.py` checks the main summaries against the
macros; the rest are checked by reading.

## Reproduce

```bash
make bootstrap                       # uv sync --extra dev
make test                            # pipeline and macro checks
export HUGGING_FACE_TOKEN=...        # access to the certified Microcosm UK build
make reproduce                       # every result, figure and the paper
# or step by step:
make e3                              # tariff scenario
make first-pass                      # decile-table analysis (public data)
make second-stage                    # household stage on Microcosm UK
make deflated                        # deflated-input and 2022-rules checks
make lcfs-validation                 # LCFS cross-check (licensed LCFS files)
make grid
make paper
make check                           # every results JSON behind a quoted number
                                     # matches its pinned hash
```

`make reproduce` starts from the committed `results/`: the energy stage and
the LCFS check read each other's output, so it cannot start from an empty
folder. The two packaged CSVs in `uk_trade_shock_study/data/` are built from
HMRC files that are not distributed (`analysis/build_trade_by_sic.py`,
`analysis/build_measured_shocks.py`).

## Data

The first pass uses only public inputs, pinned by SHA256 in
`uk_trade_shock_study/incidence.py` and listed in `NOTES.md`.

The household-level stage, including the tariff (E3) earnings channel, uses
the certified Microcosm UK 2024-25 dataset, resolved by
`policyengine.uk.managed_microsimulation()` from the policyengine.py 6.31.4
release bundle (`policyengine[uk]==6.31.4` in `pyproject.toml`, which pins
policyengine-uk 3.11.1):

- build `uk-frs-calibration-attempt-20261219T200441Z-ec078bb0`
- SHA256 `50541929dab9bcab378b77fb57744457be1b250630111f2abf585a50d831fc1b`
- 77,868 household records; household weights sum to 29.0m (2.1% above the
  ONS count of 28.4m); person weights sum to 69.1m

The dataset is derived from the Family Resources Survey, with imputations
from the Living Costs and Food Survey, the Wealth and Assets Survey and the
Survey of Personal Incomes. These are licensed through the UK Data Service,
so it cannot be redistributed here. It lives in a
private Hugging Face repository: set `HUGGING_FACE_TOKEN` (or run
`huggingface-cli login`) with an account that has access. Microcosm UK
carries inputs for 2024-25 only; the energy scripts copy every input into
2023 (and 2022 for the uprating comparison) before simulating.

## Licence

AGPL-3.0, the PolicyEngine convention (see `LICENSE`).
