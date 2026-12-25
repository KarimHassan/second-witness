import numpy as np
import pytest

from src.quantlib.attribution import BrinsonResult


def make_result(allocation, selection, interaction,
                portfolio_return, benchmark_return, active_return):
    return BrinsonResult(
        sectors=(),
        portfolio_return=portfolio_return,
        benchmark_return=benchmark_return,
        active_return=active_return,
        allocation=allocation,
        selection=selection,
        interaction=interaction,
    )


def test_total_effect_is_sum_of_three_effects():
    result = make_result(0.010, 0.020, 0.005, 0.100, 0.065, 0.035)
    # 0.010 + 0.020 + 0.005 = 0.035
    assert result.total_effect == pytest.approx(0.035, abs=1e-15)


def test_total_effect_with_mixed_signs():
    result = make_result(-0.030, 0.012, -0.004, 0.028, 0.050, -0.022)
    # -0.030 + 0.012 - 0.004 = -0.022
    assert result.total_effect == pytest.approx(-0.022, abs=1e-15)


def test_total_effect_exact_for_binary_fractions():
    result = make_result(0.25, -0.125, 0.0625, 0.5, 0.3125, 0.1875)
    # 0.25 - 0.125 + 0.0625 = 0.1875, exactly representable
    assert result.total_effect == 0.1875


@pytest.mark.parametrize(
    "allocation, selection, interaction, expected",
    [
        (0.5, 0.0, 0.0, 0.5),    # 0.5 + 0 + 0 = 0.5
        (0.0, 0.25, 0.0, 0.25),  # 0 + 0.25 + 0 = 0.25
        (0.0, 0.0, 0.125, 0.125),  # 0 + 0 + 0.125 = 0.125
    ],
)
def test_total_effect_includes_each_effect(allocation, selection, interaction, expected):
    # benchmark return 0, so portfolio return = active return = expected
    result = make_result(allocation, selection, interaction, expected, 0.0, expected)
    assert result.total_effect == expected


def test_total_effect_is_computed_from_the_effects():
    # Deliberately inconsistent active_return, to check the documented formula
    result = make_result(0.25, 0.25, 0.25, 2.0, 1.0, 1.0)
    # 0.25 + 0.25 + 0.25 = 0.75
    assert result.total_effect == 0.75


def test_total_effect_matches_active_return_for_brinson_decomposition():
    wp = np.array([0.6, 0.4])
    wb = np.array([0.5, 0.5])
    rp = np.array([0.10, 0.02])
    rb = np.array([0.08, 0.04])

    allocation = float(np.sum((wp - wb) * rb))          # 0.1*0.08 - 0.1*0.04 = 0.004
    selection = float(np.sum(wb * (rp - rb)))           # 0.5*0.02 - 0.5*0.02 = 0.0
    interaction = float(np.sum((wp - wb) * (rp - rb)))  # 0.1*0.02 + 0.1*0.02 = 0.004

    # R_p = 0.6*0.10 + 0.4*0.02 = 0.068; R_b = 0.5*0.08 + 0.5*0.04 = 0.060
    result = make_result(allocation, selection, interaction, 0.068, 0.060, 0.008)

    # 0.004 + 0.0 + 0.004 = 0.008
    assert result.total_effect == pytest.approx(0.008, abs=1e-15)
    assert result.total_effect == pytest.approx(result.active_return, abs=1e-15)


# LOOKS WRONG: the effects sum to `active_return` "exactly", I would expect equality only within rounding tolerance, because separately computed floating-point sums need not be bit-identical to R_p - R_b.
