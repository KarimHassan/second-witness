import numpy as np
import pytest

from akkudoktoreos.optimization.terminalvalue import ValueCurve


def concave_curve():
    # Segment slopes: 0.30, 0.20, 0.10 EUR per 1000 Wh (concave)
    return ValueCurve(
        energy_wh=np.array([0.0, 1000.0, 3000.0, 6000.0]),
        value_eur=np.array([0.0, 0.30, 0.70, 1.00]),
        clamp_at_zero=True,
        residual_energy_wh=6000.0,
    )


def lookahead_curve():
    # value_eur = operating_eur + continuation_eur at every breakpoint
    return ValueCurve(
        energy_wh=np.array([0.0, 2000.0, 5000.0]),
        value_eur=np.array([0.50, 0.90, 1.50]),
        operating_eur=np.array([0.20, 0.40, 0.80]),
        continuation_eur=np.array([0.30, 0.50, 0.70]),
        clamp_at_zero=False,
        residual_energy_wh=5000.0,
    )


@pytest.mark.parametrize(
    "energy_wh, expected",
    [
        (1000.0, 0.30),  # breakpoint 1
        (3000.0, 0.70),  # breakpoint 2
        (6000.0, 1.00),  # breakpoint 3
    ],
)
def test_concave_curve_returns_value_at_breakpoints(energy_wh, expected):
    assert concave_curve().value(energy_wh) == pytest.approx(expected)


@pytest.mark.parametrize(
    "energy_wh, expected",
    [
        (500.0, 0.15),  # 0.00 + (500 - 0) / 1000 * (0.30 - 0.00)
        (1500.0, 0.40),  # 0.30 + (1500 - 1000) / 2000 * (0.70 - 0.30)
        (2500.0, 0.60),  # 0.30 + (2500 - 1000) / 2000 * (0.70 - 0.30)
        (4500.0, 0.85),  # 0.70 + (4500 - 3000) / 3000 * (1.00 - 0.70)
    ],
)
def test_concave_curve_interpolates_linearly(energy_wh, expected):
    assert concave_curve().value(energy_wh) == pytest.approx(expected)


@pytest.mark.parametrize("energy_wh", [0.0, -1.0, -5000.0])
def test_concave_curve_credits_zero_at_or_below_zero(energy_wh):
    # energy <= 0 -> credit 0
    assert concave_curve().value(energy_wh) == pytest.approx(0.0)


@pytest.mark.parametrize("energy_wh", [0.0, -100.0])
def test_clamp_gives_zero_even_if_first_breakpoint_value_is_nonzero(energy_wh):
    curve = ValueCurve(
        energy_wh=np.array([1000.0, 2000.0]),
        value_eur=np.array([0.40, 0.60]),
        clamp_at_zero=True,
        residual_energy_wh=2000.0,
    )
    # clamp_at_zero and energy <= 0 -> 0, not the first value 0.40
    assert curve.value(energy_wh) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "energy_wh, expected",
    [
        (0.0, 0.50),  # empty battery keeps the first value
        (2000.0, 0.90),  # breakpoint 1
        (5000.0, 1.50),  # breakpoint 2
    ],
)
def test_lookahead_curve_returns_value_at_breakpoints(energy_wh, expected):
    assert lookahead_curve().value(energy_wh) == pytest.approx(expected)


@pytest.mark.parametrize(
    "energy_wh, expected",
    [
        (500.0, 0.60),  # 0.50 + 500 / 2000 * (0.90 - 0.50)
        (1000.0, 0.70),  # 0.50 + 1000 / 2000 * (0.90 - 0.50)
        (3000.0, 1.10),  # 0.90 + (3000 - 2000) / 3000 * (1.50 - 0.90)
    ],
)
def test_lookahead_curve_interpolates_linearly(energy_wh, expected):
    assert lookahead_curve().value(energy_wh) == pytest.approx(expected)


@pytest.mark.parametrize(
    "energy_wh, expected",
    [
        (-1000.0, 0.50),  # below first breakpoint -> first end value
        (8000.0, 1.50),  # above last breakpoint -> last end value
    ],
)
def test_lookahead_curve_holds_end_values_outside_range(energy_wh, expected):
    assert lookahead_curve().value(energy_wh) == pytest.approx(expected)


def test_value_returns_float():
    # 0.30 + (2000 - 1000) / 2000 * (0.70 - 0.30) = 0.50
    result = concave_curve().value(2000.0)
    assert isinstance(result, float)
    assert result == pytest.approx(0.50)


def test_value_does_not_modify_curve():
    curve = lookahead_curve()
    curve.value(1234.0)
    np.testing.assert_array_equal(curve.energy_wh, [0.0, 2000.0, 5000.0])
    np.testing.assert_array_equal(curve.value_eur, [0.50, 0.90, 1.50])


# NOT SETTLED: with clamp_at_zero=True, what is credited above the last breakpoint: the last value held flat, or an extension of the curve?
# NOT SETTLED: with clamp_at_zero=True and a first breakpoint above 0 Wh, is energy between 0 and that breakpoint interpolated from (0, 0) or credited the first value?
