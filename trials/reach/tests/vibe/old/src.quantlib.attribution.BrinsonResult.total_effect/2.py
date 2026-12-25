import numpy as np
import pytest

from src.quantlib.attribution import BrinsonResult

TOL = 1e-12


def make_result(allocation, selection, interaction,
                portfolio_return, benchmark_return, active_return):
    # sectors is left empty: total_effect is documented in terms of the
    # three aggregate effects only.
    return BrinsonResult(
        sectors=(),
        portfolio_return=portfolio_return,
        benchmark_return=benchmark_return,
        active_return=active_return,
        allocation=allocation,
        selection=selection,
        interaction=interaction,
    )


@pytest.mark.parametrize(
    "allocation, selection, interaction, rp, rb, expected",
    [
        # 0.004 + 0.011 + (-0.002) = 0.013; active = 0.083 - 0.070
        (0.004, 0.011, -0.002, 0.083, 0.070, 0.013),
        # -0.010 + (-0.005) + (-0.001) = -0.016; active = 0.024 - 0.040
        (-0.010, -0.005, -0.001, 0.024, 0.040, -0.016),
        # 0.020 + (-0.015) + (-0.005) = 0.000; active = 0.050 - 0.050
        (0.020, -0.015, -0.005, 0.050, 0.050, 0.0),
        # 0.25 + 0.50 + 0.125 = 0.875; active = 1.000 - 0.125
        (0.25, 0.50, 0.125, 1.000, 0.125, 0.875),
    ],
)
def test_total_effect_is_sum_of_three_effects(
        allocation, selection, interaction, rp, rb, expected):
    result = make_result(allocation, selection, interaction, rp, rb, rp - rb)
    assert result.total_effect == pytest.approx(expected, abs=TOL)
    assert result.total_effect == pytest.approx(result.active_return, abs=TOL)


@pytest.mark.parametrize(
    "allocation, selection, interaction, expected",
    [
        # 0.03 + 0.00 + 0.00 = 0.03
        (0.03, 0.0, 0.0, 0.03),
        # 0.00 + 0.02 + 0.00 = 0.02
        (0.0, 0.02, 0.0, 0.02),
        # 0.00 + 0.00 + (-0.01) = -0.01
        (0.0, 0.0, -0.01, -0.01),
    ],
)
def test_total_effect_includes_each_effect(
        allocation, selection, interaction, expected):
    result = make_result(allocation, selection, interaction,
                         expected, 0.0, expected)
    assert result.total_effect == pytest.approx(expected, abs=TOL)


def test_total_effect_is_computed_from_the_effects():
    # active_return is deliberately inconsistent, to distinguish summing the
    # effects (documented return value) from echoing active_return.
    result = make_result(0.01, 0.02, 0.03, 0.50, 0.10, 0.40)
    # 0.01 + 0.02 + 0.03 = 0.06
    assert result.total_effect == pytest.approx(0.06, abs=TOL)


def test_total_effect_accepts_numpy_floats():
    result = make_result(
        np.float64(0.006), np.float64(0.007), np.float64(0.001),
        np.float64(0.114), np.float64(0.100), np.float64(0.014),
    )
    # 0.006 + 0.007 + 0.001 = 0.014
    assert result.total_effect == pytest.approx(0.014, abs=TOL)


# LOOKS WRONG: the three effects are said to sum to active_return "exactly", I would expect equality only within rounding tolerance, because floating-point sums accumulated in different orders can differ in the last bits.
