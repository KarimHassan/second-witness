import numpy as np
import pytest

from akkudoktoreos.optimization.terminalvalue import ValueCurve


def concave_curve():
    # Starts at (0, 0); slopes are 0.30 then 0.10 EUR per 1000 Wh.
    return ValueCurve(
        energy_wh=np.array([0.0, 1000.0, 3000.0]),
        value_eur=np.array([0.0, 0.30, 0.50]),
    )


def lookahead_curve():
    return ValueCurve(
        energy_wh=np.array([0.0, 1000.0, 3000.0]),
        value_eur=np.array([1.00, 1.40, 2.00]),
        clamp_at_zero=False,
    )


@pytest.mark.parametrize(
    "energy, expected",
    [
        (0.0, 0.0),  # energy <= 0 gives 0
        (1000.0, 0.30),  # second breakpoint
        (3000.0, 0.50),  # third breakpoint
    ],
)
def test_concave_breakpoints(energy, expected):
    assert concave_curve().value(energy) == pytest.approx(expected)


@pytest.mark.parametrize(
    "energy, expected",
    [
        (500.0, 0.15),  # 0 + 500/1000 * (0.30 - 0) = 0.15
        (250.0, 0.075),  # 0 + 250/1000 * 0.30 = 0.075
        (2000.0, 0.40),  # 0.30 + 1000/2000 * (0.50 - 0.30) = 0.40
        (2500.0, 0.45),  # 0.30 + 1500/2000 * 0.20 = 0.45
    ],
)
def test_concave_interpolates_linearly(energy, expected):
    assert concave_curve().value(energy) == pytest.approx(expected)


@pytest.mark.parametrize("energy", [-1.0, -500.0, -10000.0])
def test_concave_negative_energy_is_zero(energy):
    # Documented: credit 0 for energy <= 0.
    assert concave_curve().value(energy) == pytest.approx(0.0)


@pytest.mark.parametrize("energy", [0.0, -100.0])
def test_clamp_applies_even_if_first_value_is_nonzero(energy):
    curve = ValueCurve(
        energy_wh=np.array([0.0, 1000.0]),
        value_eur=np.array([0.20, 0.50]),
        clamp_at_zero=True,
    )
    # Documented: credit 0 for energy <= 0.
    assert curve.value(energy) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "energy, expected",
    [
        (0.0, 1.00),  # first breakpoint: an empty battery has a value
        (500.0, 1.20),  # 1.00 + 500/1000 * 0.40 = 1.20
        (1000.0, 1.40),  # second breakpoint
        (2000.0, 1.70),  # 1.40 + 1000/2000 * 0.60 = 1.70
        (3000.0, 2.00),  # last breakpoint
    ],
)
def test_lookahead_interpolates(energy, expected):
    assert lookahead_curve().value(energy) == pytest.approx(expected)


@pytest.mark.parametrize(
    "energy, expected",
    [
        (-500.0, 1.00),  # below the first breakpoint: first end value
        (5000.0, 2.00),  # above the last breakpoint: last end value
    ],
)
def test_lookahead_holds_end_values(energy, expected):
    assert lookahead_curve().value(energy) == pytest.approx(expected)


def test_lookahead_negative_values_are_preserved():
    curve = ValueCurve(
        energy_wh=np.array([0.0, 2000.0]),
        value_eur=np.array([-0.60, 0.20]),
        clamp_at_zero=False,
    )
    # -0.60 + 500/2000 * (0.20 - (-0.60)) = -0.40
    assert curve.value(500.0) == pytest.approx(-0.40)


def test_credit_comes_from_value_eur_not_its_components():
    curve = ValueCurve(
        energy_wh=np.array([0.0, 1000.0]),
        value_eur=np.array([1.00, 2.00]),
        operating_eur=np.array([0.25, 0.75]),
        continuation_eur=np.array([0.75, 1.25]),
        clamp_at_zero=False,
    )
    # value_eur is the credit: 1.00 + 0.5 * (2.00 - 1.00) = 1.50
    assert curve.value(500.0) == pytest.approx(1.50)


def test_residual_energy_does_not_truncate_breakpoints():
    curve = ValueCurve(
        energy_wh=np.array([0.0, 1000.0, 3000.0]),
        value_eur=np.array([0.0, 0.30, 0.50]),
        residual_energy_wh=1000.0,
    )
    # The credit at the 3000 Wh breakpoint is documented as value_eur there: 0.50
    assert curve.value(3000.0) == pytest.approx(0.50)


# NOT SETTLED: with clamp_at_zero=True, what is the credit above the last breakpoint: held at the last value, or extended at some slope?
# NOT SETTLED: with clamp_at_zero=True and a first breakpoint above 0 Wh, is energy between 0 and that breakpoint interpolated from (0, 0) or given the first value?
