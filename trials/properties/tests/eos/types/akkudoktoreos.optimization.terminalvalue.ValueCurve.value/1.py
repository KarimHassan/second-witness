import numpy as np
import pytest

from akkudoktoreos.optimization.terminalvalue import ValueCurve


def concave_curve():
    # Slopes: 0.30 EUR/kWh, then 0.20, then 0.10 (concave)
    return ValueCurve(
        energy_wh=np.array([0.0, 1000.0, 3000.0, 6000.0]),
        value_eur=np.array([0.0, 0.30, 0.70, 1.00]),
        residual_energy_wh=3000.0,
    )


def lookahead_curve():
    # operating + continuation equals value at every breakpoint
    return ValueCurve(
        energy_wh=np.array([500.0, 1500.0, 3500.0]),
        value_eur=np.array([0.20, 0.60, 0.80]),
        operating_eur=np.array([0.05, 0.25, 0.30]),
        continuation_eur=np.array([0.15, 0.35, 0.50]),
        clamp_at_zero=False,
    )


@pytest.mark.parametrize(
    "energy, expected",
    [
        (1000.0, 0.30),  # breakpoint 1
        (3000.0, 0.70),  # breakpoint 2
        (6000.0, 1.00),  # breakpoint 3, last
    ],
)
def test_concave_value_at_breakpoints(energy, expected):
    assert concave_curve().value(energy) == pytest.approx(expected)


@pytest.mark.parametrize(
    "energy, expected",
    [
        (500.0, 0.15),  # 0 + (500/1000) * 0.30
        (1500.0, 0.40),  # 0.30 + (500/2000) * 0.40
        (2000.0, 0.50),  # 0.30 + (1000/2000) * 0.40
        (4000.0, 0.80),  # 0.70 + (1000/3000) * 0.30
    ],
)
def test_concave_linear_between_breakpoints(energy, expected):
    assert concave_curve().value(energy) == pytest.approx(expected)


@pytest.mark.parametrize("energy", [0.0, -1.0, -5000.0])
def test_concave_zero_for_non_positive_energy(energy):
    # stated: credit 0 for energy <= 0
    assert concave_curve().value(energy) == pytest.approx(0.0)


@pytest.mark.parametrize("energy", [0.0, -100.0])
def test_clamp_overrides_nonzero_first_value(energy):
    curve = ValueCurve(
        energy_wh=np.array([0.0, 1000.0]),
        value_eur=np.array([0.50, 1.00]),
        clamp_at_zero=True,
    )
    # stated: credit 0 for energy <= 0, regardless of the stored value
    assert curve.value(energy) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "energy, expected",
    [
        (500.0, 0.20),  # breakpoint 0
        (1000.0, 0.40),  # 0.20 + (500/1000) * 0.40
        (1500.0, 0.60),  # breakpoint 1
        (2500.0, 0.70),  # 0.60 + (1000/2000) * 0.20
        (3500.0, 0.80),  # breakpoint 2
    ],
)
def test_lookahead_interpolates_value_eur(energy, expected):
    assert lookahead_curve().value(energy) == pytest.approx(expected)


@pytest.mark.parametrize("energy", [-100.0, 0.0, 250.0])
def test_lookahead_holds_first_value_below_range(energy):
    # end value on the low side = 0.20; an empty battery has a value
    assert lookahead_curve().value(energy) == pytest.approx(0.20)


@pytest.mark.parametrize("energy", [4000.0, 100000.0])
def test_lookahead_holds_last_value_above_range(energy):
    # end value on the high side = 0.80
    assert lookahead_curve().value(energy) == pytest.approx(0.80)


def test_lookahead_empty_battery_at_zero_breakpoint_has_value():
    curve = ValueCurve(
        energy_wh=np.array([0.0, 2000.0]),
        value_eur=np.array([0.10, 0.50]),
        clamp_at_zero=False,
    )
    # breakpoint at 0 Wh carries 0.10 and is not clamped
    assert curve.value(0.0) == pytest.approx(0.10)


def test_value_does_not_modify_curve():
    curve = concave_curve()
    curve.value(2000.0)
    np.testing.assert_array_equal(curve.energy_wh, [0.0, 1000.0, 3000.0, 6000.0])
    np.testing.assert_array_equal(curve.value_eur, [0.0, 0.30, 0.70, 1.00])


# NOT SETTLED: concave curve above its last breakpoint; should the credit stay at the last value or continue along the last slope?
# NOT SETTLED: concave curve whose first breakpoint is above 0 Wh; between 0 and that breakpoint, should the credit interpolate from (0, 0) or hold the first value?
