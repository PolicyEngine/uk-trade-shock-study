"""Summaries the paper states in words, checked against its macros.

A rerun can move a number without breaking a build, and leave a phrase such
as "the bottom four deciles" behind.  Each test names the phrase it guards.
"""

import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
DECILES = ["One", "Two", "Three", "Four", "Five",
           "Six", "Seven", "Eight", "Nine", "Ten"]


def _macros():
    out = {}
    for path in PAPER.glob("generated_*.tex"):
        for name, value in re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}",
                                      path.read_text()):
            out[name] = value
    return out


M = _macros()


def num(name):
    text = M[name].replace("$-$", "-").replace("$", "").replace(",", "")
    return float(text.replace("{", "").replace("}", "").replace("+", ""))


def test_support_is_close_to_the_full_cost_in_the_bottom_four_deciles():
    rates = [num(f"SsCushionPctOneDpDec{d}") for d in DECILES]
    assert all(rate >= 99 for rate in rates[:4])
    assert all(rate < 98 for rate in rates[4:])
    # "on either attribution", highest at the bottom and lowest at the top
    energy = [num(f"SsEnergySpecificPctDec{d}") for d in DECILES]
    for stack in (rates, energy):
        assert stack[0] == max(stack) and stack[-1] == min(stack)


def test_modelled_guarantee_is_about_a_third_above_its_recorded_cost():
    assert 1.28 < num("SsEpgBn") / num("SsEpgOutturnBn") < 1.38


def test_half_the_uprating_shortfall_is_on_the_state_pension():
    share = num("SsLagReformStatePensionBn") / num("SsLagReformBn")
    assert 0.47 < share < 0.53


def test_shortfall_exceeds_the_payments_in_the_upper_nine_deciles():
    for prefix in ("SsLagDec", "SsLagNine", "SsLagNoSyn"):
        assert all(num(f"{prefix}{d}NetGbp") < 0 for d in DECILES[1:]), prefix
    # "close, and depends on the variant" in the bottom decile
    assert num("SsLagDecOneNetGbp") < 0 < num("SsLagNineOneNetGbp")
    assert all(abs(num(f"{prefix}OneNetGbp")) < 120
               for prefix in ("SsLagDec", "SsLagNine", "SsLagNoSyn"))


def test_tariff_rates_are_within_two_points_of_the_uniform_loss():
    assert abs(num("EThreeUnifWageTaxBenGapPts")) <= 2
    assert abs(num("EThreeUnifDispTaxBenGapPts")) <= 2


def test_price_paths_move_the_full_stack_by_three_points():
    assert 2.5 <= num("SsFullRateMaxPct") - num("SsFullRateMinPct") < 3.5


def test_tariff_loss_falls_mostly_on_the_top_four_deciles():
    top = sum(num(f"EThreeLossSharePctDec{d}") for d in DECILES[6:])
    assert top > 70
    assert num("EThreeLossSharePctDecOne") < 1


def test_guarantee_absorbs_between_a_third_and_a_half_on_every_path():
    rates = [num(f"SsSeas{path}EpgRatePct")
             for path in ("CwActual", "CwHeld", "EqActual", "EqHeld")]
    assert min(rates) > 33 and max(rates) < 50


def test_rates_are_one_to_three_points_lower_without_synthetic_records():
    gaps = [num("EThreeDispTaxBenRatePct") - num("EThreeNoSynDispTaxBenRatePct"),
            num("EThreeWageTaxBenRatePct") - num("EThreeNoSynWageTaxBenRatePct")]
    assert all(0.95 <= gap <= 3.05 for gap in gaps)


def test_over_two_fifths_fall_short_where_the_average_covers_the_full_cost():
    # "support that matched the full cost ... still left X-Y per cent"
    assert 40 < num("SsHhFullUnderBottomFourMin") < num("SsHhFullUnderBottomFourMax") < 50
    # the shares fall when energy use is lower and rise with no rebase
    assert num("SsHhOutturnUnderBottomFourMax") < num("SsHhFullUnderBottomFourMin")
    assert num("SsHhUnityUnderBottomFourMin") > num("SsHhFullUnderBottomFourMax")


def test_atkinson_ratios_are_below_one_at_both_floors():
    names = ["SsWelfPremiumGammaOne", "SsWelfPremiumGammaTwo",
             "SsWelfPremiumGammaOneHighFloor", "SsWelfPremiumGammaTwoHighFloor"]
    assert all(num(name) < 1 for name in names)


def test_closing_paragraph_orders_of_magnitude():
    assert 1.8 < num("SsDiscretionaryRatePct") / num("SsEpgRatePct") < 2.0
    assert 14.5 <= (num("SsOutturnFullRatePct")
                    - num("SsOutturnPriceFullRatePct")) <= 15.5
    assert 2.5 <= num("SsFullRateMaxPct") - num("SsFullRateMinPct") <= 3.5


def test_full_stack_is_a_little_under_half_of_all_inflation():
    assert 45 <= num("SsAllInflationFullRatePct") < 50
