import numpy as np
import pytest

from akkudoktoreos.optimization.terminalvalue import ValueCurve


def make_concave():
    return ValueCurve(
        energy_wh=np.array([0.0, 1000.0, 3000.0, 6000.0]),
        value_eur=np.array([0.0, 0.30, 0.70, 1.00]),
    )


def make_lookahead():
    return ValueCurve(
        energy_wh=np.array([500.0, 1500.0, 3500.0]),
        value_eur=np.array([-0.40, 0.10, 0.50]),
        clamp_at_zero=False,
    )


@pytest.mark.parametrize(
    "energy_wh, expected",
    [
        (1000.0, 0.30),  # second breakpoint
        (3000.0, 0.70),  # third breakpoint
        (6000.0, 1.00),  # last breakpoint
    ],
)
def test_concave_curve_returns_breakpoint_values(energy_wh, expected):
    assert make_concave().value(energy_wh) == pytest.approx(expected)


@pytest.mark.parametrize(
    "energy_wh, expected",
    [
        (500.0, 0.15),  # 0.00 + (500 - 0) / 1000 * (0.30 - 0.00) = 0.15
        (1500.0, 0.40),  # 0.30 + (1500 - 1000) / 2000 * (0.70 - 0.30) = 0.40
        (5000.0, 0.90),  # 0.70 + (5000 - 3000) / 3000 * (1.00 - 0.70) = 0.90
    ],
)
def test_concave_curve_interpolates_linearly(energy_wh, expected):
    assert make_concave().value(energy_wh) == pytest.approx(expected)


@pytest.mark.parametrize("energy_wh", [0.0, -1.0, -5000.0])
def test_concave_curve_credits_zero_for_non_positive_energy(energy_wh):
    # clamp_at_zero: credit is 0 for energy <= 0
    assert make_concave().value(energy_wh) == pytest.approx(0.0)


@pytest.mark.parametrize("energy_wh", [0.0, -100.0])
def test_clamp_applies_even_if_breakpoint_values_are_not_zero(energy_wh):
    curve = ValueCurve(
        energy_wh=np.array([0.0, 1000.0]),
        value_eur=np.array([0.20, 0.60]),
        clamp_at_zero=True,
    )
    # energy <= 0 gives 0, not the first value 0.20
    assert curve.value(energy_wh) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "energy_wh, expected",
    [
        (500.0, -0.40),  # first breakpoint
        (1000.0, -0.15),  # -0.40 + (1000 - 500) / 1000 * (0.10 - (-0.40)) = -0.15
        (1500.0, 0.10),  # second breakpoint
        (2500.0, 0.30),  # 0.10 + (2500 - 1500) / 2000 * (0.50 - 0.10) = 0.30
        (3500.0, 0.50),  # last breakpoint
    ],
)
def test_lookahead_curve_interpolates_linearly(energy_wh, expected):
    assert make_lookahead().value(energy_wh) == pytest.approx(expected)


@pytest.mark.parametrize("energy_wh", [0.0, 250.0, -1000.0])
def test_lookahead_curve_holds_first_value_below_range(energy_wh):
    # end value below the first breakpoint = -0.40, with no clamp to 0
    assert make_lookahead().value(energy_wh) == pytest.approx(-0.40)


@pytest.mark.parametrize("energy_wh", [4000.0, 100000.0])
def test_lookahead_curve_holds_last_value_above_range(energy_wh):
    # end value above the last breakpoint = 0.50
    assert make_lookahead().value(energy_wh) == pytest.approx(0.50)


def test_lookahead_empty_battery_has_its_own_value():
    curve = ValueCurve(
        energy_wh=np.array([0.0, 2000.0]),
        value_eur=np.array([0.25, 0.75]),
        clamp_at_zero=False,
    )
    # breakpoint at 0 Wh carries 0.25 EUR and is not replaced by 0
    assert curve.value(0.0) == pytest.approx(0.25)


def test_value_returns_float():
    # 0.00 + (250 / 1000) * 0.30 = 0.075
    result = make_concave().value(250.0)
    assert isinstance(result, float)
    assert result == pytest.approx(0.075)


# NOT SETTLED: credit above the last breakpoint when clamp_at_zero is True; should it stay at the last value or follow some other extrapolation?
# NOT SETTLED: credit between 0 and a first breakpoint above 0 Wh when clamp_at_zero is True; should it hold the first value or interpolate from (0 Wh, 0 EUR)?
