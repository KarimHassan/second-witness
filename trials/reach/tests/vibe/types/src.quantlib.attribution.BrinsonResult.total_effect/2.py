import numpy as np
import pytest

from src.quantlib.attribution import BrinsonResult, SectorEffect


def make_result(allocation, selection, interaction, portfolio_return,
                benchmark_return, active_return, sectors=()):
    return BrinsonResult(
        sectors=sectors,
        portfolio_return=portfolio_return,
        benchmark_return=benchmark_return,
        active_return=active_return,
        allocation=allocation,
        selection=selection,
        interaction=interaction,
    )


@pytest.mark.parametrize(
    "allocation, selection, interaction, expected",
    [
        # 0.5 + 0.25 + 0.125 = 0.875
        (0.5, 0.25, 0.125, 0.875),
        # -0.5 + -0.25 + -0.125 = -0.875
        (-0.5, -0.25, -0.125, -0.875),
        # 0.5 + -0.75 + 0.125 = -0.125
        (0.5, -0.75, 0.125, -0.125),
        # 0.25 + 0 + 0 = 0.25 (allocation only)
        (0.25, 0.0, 0.0, 0.25),
        # 0 + 0.25 + 0 = 0.25 (selection only)
        (0.0, 0.25, 0.0, 0.25),
        # 0 + 0 + 0.25 = 0.25 (interaction only)
        (0.0, 0.0, 0.25, 0.25),
        # 0.5 + -0.25 + -0.25 = 0 (effects cancel)
        (0.5, -0.25, -0.25, 0.0),
    ],
)
def test_total_effect_is_sum_of_three_effects(allocation, selection,
                                              interaction, expected):
    # benchmark = 0.0625, portfolio = 0.0625 + expected, active = expected
    result = make_result(allocation, selection, interaction,
                         0.0625 + expected, 0.0625, expected)

    assert result.total_effect == expected
    assert result.total_effect == result.active_return


def test_total_effect_for_two_sector_portfolio():
    # R_p = 0.6*0.10 + 0.4*0.02 = 0.068
    # R_b = 0.5*0.08 + 0.5*0.04 = 0.060
    # sector A: allocation (0.6-0.5)*(0.08-0.06) = 0.002
    #           selection 0.5*(0.10-0.08) = 0.010
    #           interaction (0.6-0.5)*(0.10-0.08) = 0.002
    # sector B: allocation (0.4-0.5)*(0.04-0.06) = 0.002
    #           selection 0.5*(0.02-0.04) = -0.010
    #           interaction (0.4-0.5)*(0.02-0.04) = 0.002
    sectors = (
        SectorEffect("A", 0.6, 0.5, 0.10, 0.08, 0.002, 0.010, 0.002),
        SectorEffect("B", 0.4, 0.5, 0.02, 0.04, 0.002, -0.010, 0.002),
    )
    # allocation 0.004, selection 0.000, interaction 0.004
    result = make_result(0.004, 0.0, 0.004, 0.068, 0.060, 0.008, sectors)

    # 0.004 + 0.000 + 0.004 = 0.008
    assert result.total_effect == pytest.approx(0.008, abs=1e-15)
    # R_p - R_b = 0.068 - 0.060 = 0.008
    assert result.total_effect == pytest.approx(result.active_return, abs=1e-15)


def test_total_effect_keeps_small_values():
    # 1e-10 + 2e-10 + 3e-10 = 6e-10
    result = make_result(1e-10, 2e-10, 3e-10, 6e-10, 0.0, 6e-10)

    assert result.total_effect == pytest.approx(6e-10, rel=1e-12, abs=0.0)


def test_total_effect_accepts_numpy_floats():
    # 0.5 + 0.25 + -0.125 = 0.625
    result = make_result(np.float64(0.5), np.float64(0.25), np.float64(-0.125),
                         np.float64(0.625), np.float64(0.0), np.float64(0.625))

    assert result.total_effect == 0.625


def test_total_effect_is_stable_and_leaves_fields_unchanged():
    # 0.5 + 0.25 + 0.125 = 0.875
    result = make_result(0.5, 0.25, 0.125, 1.0, 0.125, 0.875)

    assert result.total_effect == 0.875
    assert result.total_effect == 0.875
    assert (result.allocation, result.selection, result.interaction) == (
        0.5, 0.25, 0.125)
    assert result.active_return == 0.875


# LOOKS WRONG: the three effects "sum to active_return exactly", I would expect equality only to within floating-point rounding, because separately computed floating-point sums and differences can differ in the last bits.
