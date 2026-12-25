import numpy as np
import pytest

from akkudoktoreos.optimization.terminalvalue import ValueCurve


def _concave_curve():
    # Slopes: 0.30/1000 then (0.70 - 0.30)/2000 = 0.20/1000, so the curve is concave.
    return ValueCurve(
        energy_wh=np.array([0.0, 1000.0, 3000.0]),
        value_eur=np.array([0.0, 0.30, 0.70]),
        clamp_at_zero=True,
        residual_energy_wh=3000.0,
    )


def _lookahead_curve():
    # operating_eur + continuation_eur equals value_eur at each breakpoint.
    return ValueCurve(
        energy_wh=np.array([0.0, 1000.0, 3000.0]),
        value_eur=np.array([0.20, 0.60, 0.80]),
        operating_eur=np.array([0.05, 0.25, 0.35]),
        continuation_eur=np.array([0.15, 0.35, 0.45]),
        clamp_at_zero=False,
        residual_energy_wh=3000.0,
    )


@pytest.mark.parametrize(
    "energy_wh, expected",
    [
        (1000.0, 0.30),  # breakpoint 1
        (3000.0, 0.70),  # breakpoint 2
    ],
)
def test_concave_returns_breakpoint_values(energy_wh, expected):
    assert _concave_curve().value(energy_wh) == pytest.approx(expected)


@pytest.mark.parametrize(
    "energy_wh, expected",
    [
        (250.0, 0.075),  # 0 + 250/1000 * (0.30 - 0) = 0.075
        (500.0, 0.15),  # 0 + 500/1000 * 0.30 = 0.15
        (1500.0, 0.40),  # 0.30 + 500/2000 * (0.70 - 0.30) = 0.40
        (2000.0, 0.50),  # 0.30 + 1000/2000 * 0.40 = 0.50
    ],
)
def test_concave_interpolates_linearly(energy_wh, expected):
    assert _concave_curve().value(energy_wh) == pytest.approx(expected)


@pytest.mark.parametrize("energy_wh", [0.0, -1.0, -500.0])
def test_concave_credit_is_zero_at_or_below_zero(energy_wh):
    # Documented: credit 0 for energy <= 0.
    assert _concave_curve().value(energy_wh) == pytest.approx(0.0)


@pytest.mark.parametrize("energy_wh", [0.0, -500.0])
def test_clamp_at_zero_overrides_first_breakpoint_value(energy_wh):
    curve = ValueCurve(
        energy_wh=np.array([0.0, 1000.0]),
        value_eur=np.array([0.10, 0.40]),
        clamp_at_zero=True,
    )
    # Documented: credit 0 for energy <= 0, not the first value 0.10.
    assert curve.value(energy_wh) == pytest.approx(0.0)


def test_clamp_at_zero_is_the_default():
    curve = ValueCurve(
        energy_wh=np.array([0.0, 1000.0]),
        value_eur=np.array([0.10, 0.40]),
    )
    # Default clamp_at_zero=True, so the credit at 0 Wh is 0.
    assert curve.value(0.0) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "energy_wh, expected",
    [
        (0.0, 0.20),  # an empty battery has the first value
        (500.0, 0.40),  # 0.20 + 500/1000 * (0.60 - 0.20) = 0.40
        (1000.0, 0.60),  # breakpoint 1
        (2500.0, 0.75),  # 0.60 + 1500/2000 * (0.80 - 0.60) = 0.75
        (3000.0, 0.80),  # breakpoint 2
    ],
)
def test_lookahead_interpolates_linearly(energy_wh, expected):
    assert _lookahead_curve().value(energy_wh) == pytest.approx(expected)


def test_lookahead_holds_first_value_below_range():
    # End values are used, so below 0 Wh the credit is the first value 0.20.
    assert _lookahead_curve().value(-500.0) == pytest.approx(0.20)


def test_lookahead_holds_last_value_above_range():
    # End values are used, so above 3000 Wh the credit is the last value 0.80.
    assert _lookahead_curve().value(5000.0) == pytest.approx(0.80)


def test_value_returns_float():
    # 0.30 + 500/2000 * 0.40 = 0.40, returned as a float per the signature.
    result = _concave_curve().value(1500.0)
    assert isinstance(result, float)
    assert result == pytest.approx(0.40)


def test_value_does_not_modify_curve():
    curve = _lookahead_curve()
    curve.value(1500.0)
    # A query leaves the breakpoints and credits as constructed.
    np.testing.assert_array_equal(curve.energy_wh, [0.0, 1000.0, 3000.0])
    np.testing.assert_array_equal(curve.value_eur, [0.20, 0.60, 0.80])


# NOT SETTLED: credit above the last breakpoint of the concave curve (clamp_at_zero=True); should it stay at the last value or continue along the last slope?
