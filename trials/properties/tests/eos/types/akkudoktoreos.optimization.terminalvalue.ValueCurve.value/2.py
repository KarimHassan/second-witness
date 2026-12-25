import numpy as np
import pytest

from akkudoktoreos.optimization.terminalvalue import ValueCurve


def concave_curve():
    # Slopes: 0.30/1000, 0.20/2000, 0.05/1000 EUR/Wh (decreasing, so concave)
    return ValueCurve(
        energy_wh=np.array([0.0, 1000.0, 3000.0, 4000.0]),
        value_eur=np.array([0.0, 0.30, 0.50, 0.55]),
        clamp_at_zero=True,
    )


def lookahead_curve():
    # value_eur = operating_eur + continuation_eur at each breakpoint
    return ValueCurve(
        energy_wh=np.array([0.0, 1000.0, 3000.0]),
        value_eur=np.array([0.40, 0.70, 0.90]),
        operating_eur=np.array([0.10, 0.25, 0.35]),
        continuation_eur=np.array([0.30, 0.45, 0.55]),
        clamp_at_zero=False,
    )


@pytest.mark.parametrize(
    "energy_wh, expected",
    [
        (1000.0, 0.30),  # breakpoint 1
        (3000.0, 0.50),  # breakpoint 2
        (4000.0, 0.55),  # breakpoint 3
    ],
)
def test_concave_curve_returns_credit_at_breakpoints(energy_wh, expected):
    assert concave_curve().value(energy_wh) == pytest.approx(expected)


@pytest.mark.parametrize(
    "energy_wh, expected",
    [
        (500.0, 0.15),  # 0.00 + (500 / 1000) * (0.30 - 0.00)
        (1500.0, 0.35),  # 0.30 + (500 / 2000) * (0.50 - 0.30)
        (2000.0, 0.40),  # 0.30 + (1000 / 2000) * (0.50 - 0.30)
        (3750.0, 0.5375),  # 0.50 + (750 / 1000) * (0.55 - 0.50)
    ],
)
def test_concave_curve_interpolates_linearly(energy_wh, expected):
    assert concave_curve().value(energy_wh) == pytest.approx(expected)


@pytest.mark.parametrize("energy_wh", [0.0, -1.0, -5000.0])
def test_concave_curve_credits_zero_at_or_below_zero_energy(energy_wh):
    # Documented: credit 0 for energy <= 0
    assert concave_curve().value(energy_wh) == pytest.approx(0.0)


def test_clamped_curve_credits_zero_at_zero_even_with_nonzero_first_value():
    curve = ValueCurve(
        energy_wh=np.array([0.0, 1000.0]),
        value_eur=np.array([0.20, 0.50]),
        clamp_at_zero=True,
    )
    # Documented: credit 0 for energy <= 0, regardless of the first breakpoint value
    assert curve.value(0.0) == pytest.approx(0.0)
    assert curve.value(-100.0) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "energy_wh, expected",
    [
        (0.0, 0.40),  # first breakpoint: an empty battery has a value
        (500.0, 0.55),  # 0.40 + (500 / 1000) * (0.70 - 0.40)
        (1000.0, 0.70),  # breakpoint 1
        (2500.0, 0.85),  # 0.70 + (1500 / 2000) * (0.90 - 0.70)
        (3000.0, 0.90),  # last breakpoint
    ],
)
def test_lookahead_curve_interpolates_value_eur(energy_wh, expected):
    assert lookahead_curve().value(energy_wh) == pytest.approx(expected)


@pytest.mark.parametrize(
    "energy_wh, expected",
    [
        (-500.0, 0.40),  # below the first breakpoint: first end value
        (3500.0, 0.90),  # above the last breakpoint: last end value
        (100000.0, 0.90),  # far above: still the last end value
    ],
)
def test_lookahead_curve_holds_end_values_outside_breakpoints(energy_wh, expected):
    assert lookahead_curve().value(energy_wh) == pytest.approx(expected)


def test_value_returns_a_float():
    # 0.30 + (500 / 2000) * (0.50 - 0.30) = 0.35
    result = concave_curve().value(1500.0)
    assert isinstance(result, float)
    assert result == pytest.approx(0.35)


def test_value_does_not_modify_the_curve():
    curve = concave_curve()
    curve.value(2000.0)
    np.testing.assert_array_equal(curve.energy_wh, [0.0, 1000.0, 3000.0, 4000.0])
    np.testing.assert_array_equal(curve.value_eur, [0.0, 0.30, 0.50, 0.55])


# NOT SETTLED: credit above the last breakpoint when clamp_at_zero is True, should it stay at the last value or continue along the last slope?
# NOT SETTLED: clamped curve whose first breakpoint is above 0 Wh, should energy between 0 and it be interpolated from (0, 0) or take the first breakpoint's value?
