# generated: glm / undocumented / pvsyst-wind
"""Tests for pvlib.temperature.pvsyst_cell.

The PVsyst cell-temperature model implemented by the function is

    T_cell = T_air + (poa_global * alpha_absorption * (1 - module_efficiency))
             / (u_c + u_v / wind_speed)

with defaults wind_speed=1.0, u_c=29.0, u_v=0.0, module_efficiency=0.1 and
alpha_absorption=0.9.

Every expected value below was worked out by hand from that expression.
With the default parameters the loss factor is 29.0 and the heat input is
0.9 * (1 - 0.1) = 0.81 times the irradiance, so an irradiance of 580 W/m^2
produces a rise of 0.81 * 580 / 29 = 16.2 degrees above ambient.
"""

import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell

RTOL = 1e-12


# ---------------------------------------------------------------------------
# Default parameters
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "poa_global, temp_air, expected",
    [
        # 0.81 * 0 / 29 = 0
        (0.0, 20.0, 20.0),
        # 0.81 * 580 / 29 = 16.2
        (580.0, 20.0, 36.2),
        # 0.81 * 1160 / 29 = 32.4
        (1160.0, 20.0, 52.4),
        # 0.81 * 2900 / 29 = 81
        (2900.0, 20.0, 101.0),
        # 810 / 29 = 27.93103448275862
        (1000.0, 25.0, 52.93103448275862),
        (1000.0, -10.0, 17.93103448275862),
        (580.0, -5.0, 11.2),
    ],
)
def test_default_parameters(poa_global, temp_air, expected):
    assert pvsyst_cell(poa_global, temp_air) == pytest.approx(expected, rel=RTOL)


def test_explicit_default_arguments_match_implicit_defaults():
    explicit = pvsyst_cell(
        580.0, 20.0,
        wind_speed=1.0, u_c=29.0, u_v=0.0,
        module_efficiency=0.1, alpha_absorption=0.9,
    )
    assert explicit == pytest.approx(36.2, rel=RTOL)
    assert explicit == pytest.approx(pvsyst_cell(580.0, 20.0), rel=RTOL)


def test_default_wind_speed_is_one_metre_per_second():
    # With u_v = 29 the wind term only equals 29 (loss factor 58, rise 8.1)
    # when wind_speed is 1.0.
    with_u_v = pvsyst_cell(580.0, 20.0, u_v=29.0)
    assert with_u_v == pytest.approx(28.1, rel=RTOL)
    assert with_u_v == pytest.approx(
        pvsyst_cell(580.0, 20.0, wind_speed=1.0, u_v=29.0), rel=RTOL)


def test_positional_and_keyword_arguments_agree():
    positional = pvsyst_cell(580.0, 20.0, 2.0, 29.0, 58.0, 0.1, 0.9)
    keyword = pvsyst_cell(
        poa_global=580.0, temp_air=20.0, wind_speed=2.0,
        u_c=29.0, u_v=58.0, module_efficiency=0.1, alpha_absorption=0.9,
    )
    # loss factor 29 + 58 / 2 = 58 -> 469.8 / 58 = 8.1
    assert positional == pytest.approx(28.1, rel=RTOL)
    assert keyword == pytest.approx(positional, rel=RTOL)


# ---------------------------------------------------------------------------
# Degenerate inputs and scalar behaviour
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("temp_air", [-15.0, 0.0, 12.5, 40.0])
def test_zero_irradiance_returns_air_temperature(temp_air):
    assert pvsyst_cell(0.0, temp_air) == temp_air


def test_integer_inputs_are_accepted():
    assert pvsyst_cell(580, 20) == pytest.approx(36.2, rel=RTOL)


def test_scalar_inputs_give_scalar_output():
    assert isinstance(pvsyst_cell(580.0, 20.0), float)


def test_cell_temperature_shifts_with_air_temperature():
    base = pvsyst_cell(1000.0, 20.0)
    assert pvsyst_cell(1000.0, 30.0) - base == pytest.approx(10.0, rel=RTOL)
    assert pvsyst_cell(1000.0, 0.0) - base == pytest.approx(-20.0, rel=RTOL)


def test_cell_temperature_is_linear_in_irradiance():
    low = pvsyst_cell(250.0, 20.0)
    mid = pvsyst_cell(500.0, 20.0)
    high = pvsyst_cell(750.0, 20.0)
    assert (high - 20.0) == pytest.approx(3.0 * (low - 20.0), rel=RTOL)
    assert mid == pytest.approx((low + high) / 2.0, rel=RTOL)


def test_temperature_rise_is_independent_of_air_temperature():
    rise_cold = pvsyst_cell(800.0, -10.0) - (-10.0)
    rise_hot = pvsyst_cell(800.0, 35.0) - 35.0
    assert rise_cold == pytest.approx(rise_hot, rel=RTOL)
    # 800 * 0.9 * 0.9 / 29 = 648 / 29
    assert rise_cold == pytest.approx(648.0 / 29.0, rel=RTOL)


def test_doubling_irradiance_doubles_temperature_rise():
    rise_single = pvsyst_cell(400.0, 20.0) - 20.0
    rise_double = pvsyst_cell(800.0, 20.0) - 20.0
    assert rise_double == pytest.approx(2.0 * rise_single, rel=RTOL)


def test_cell_temperature_increases_with_irradiance():
    irradiance = np.linspace(0.0, 1200.0, 25)
    result = pvsyst_cell(irradiance, 15.0)
    assert np.all(np.diff(result) > 0)


# ---------------------------------------------------------------------------
# module_efficiency
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "module_efficiency, expected",
    [
        # 580 * 0.9 * 1.0 / 29 = 18
        (0.0, 38.0),
        # 580 * 0.9 * 0.9 / 29 = 16.2
        (0.1, 36.2),
        # 580 * 0.9 * 0.8 / 29 = 14.4
        (0.2, 34.4),
        # 580 * 0.9 * 0.5 / 29 = 9
        (0.5, 29.0),
        # every watt converted to electricity, nothing left to heat the cell
        (1.0, 20.0),
    ],
)
def test_module_efficiency(module_efficiency, expected):
    result = pvsyst_cell(580.0, 20.0, module_efficiency=module_efficiency)
    assert result == pytest.approx(expected, rel=RTOL)


def test_higher_efficiency_means_cooler_cells():
    temperatures = [
        pvsyst_cell(1000.0, 20.0, module_efficiency=eta)
        for eta in (0.0, 0.1, 0.2, 0.3)
    ]
    assert np.all(np.diff(temperatures) < 0)


def test_efficiency_bounds_the_temperature_rise():
    temp_air = 20.0
    coolest = pvsyst_cell(1000.0, temp_air, module_efficiency=1.0)
    hottest = pvsyst_cell(1000.0, temp_air, module_efficiency=0.0)
    mid = pvsyst_cell(1000.0, temp_air, module_efficiency=0.1)
    assert coolest == pytest.approx(temp_air)
    # 1000 * 0.9 * 1.0 / 29 = 900 / 29
    assert hottest == pytest.approx(temp_air + 900.0 / 29.0, rel=RTOL)
    assert coolest < mid < hottest


# ---------------------------------------------------------------------------
# alpha_absorption
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "alpha_absorption, expected",
    [
        # nothing absorbed, no heating
        (0.0, 20.0),
        # 580 * 0.5 * 0.9 / 29 = 9
        (0.5, 29.0),
        # 580 * 0.9 * 0.9 / 29 = 16.2
        (0.9, 36.2),
        # 580 * 1.0 * 0.9 / 29 = 18
        (1.0, 38.0),
    ],
)
def test_alpha_absorption(alpha_absorption, expected):
    result = pvsyst_cell(580.0, 20.0, alpha_absorption=alpha_absorption)
    assert result == pytest.approx(expected, rel=RTOL)


def test_cell_temperature_increases_with_absorption():
    alpha = np.array([0.5, 0.7, 0.9, 1.0])
    result = pvsyst_cell(1000.0, 20.0, alpha_absorption=alpha)
    assert np.all(np.diff(result) > 0)


def test_absorption_and_efficiency_combine_multiplicatively():
    result = pvsyst_cell(
        580.0, 20.0, alpha_absorption=0.5, module_efficiency=0.5)
    # 580 * 0.5 * 0.5 = 145 -> 145 / 29 = 5
    assert result == pytest.approx(25.0, rel=RTOL)


# ---------------------------------------------------------------------------
# u_c
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "u_c, expected",
    [
        # 469.8 / 14.5 = 32.4
        (14.5, 52.4),
        # 469.8 / 29 = 16.2
        (29.0, 36.2),
        # 469.8 / 58 = 8.1
        (58.0, 28.1),
        # 469.8 / 116 = 4.05
        (116.0, 24.05),
    ],
)
def test_u_c(u_c, expected):
    result = pvsyst_cell(580.0, 20.0, u_c=u_c)
    assert result == pytest.approx(expected, rel=RTOL)


def test_cell_temperature_decreases_with_larger_loss_coefficient():
    u_c = np.array([15.0, 20.0, 29.0, 40.0, 60.0])
    result = pvsyst_cell(1000.0, 20.0, u_c=u_c)
    assert np.all(np.diff(result) < 0)


def test_doubling_loss_factor_halves_temperature_rise():
    rise_single = pvsyst_cell(1000.0, 20.0, u_c=29.0) - 20.0
    rise_double = pvsyst_cell(1000.0, 20.0, u_c=58.0) - 20.0
    assert rise_double == pytest.approx(rise_single / 2.0, rel=RTOL)


# ---------------------------------------------------------------------------
# u_v and wind_speed
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "u_v, wind_speed, expected",
    [
        # loss factor 29 + 29 / 1.0 = 58   -> 469.8 / 58   = 8.1
        (29.0, 1.0, 28.1),
        # loss factor 29 + 58 / 2.0 = 58   -> 469.8 / 58   = 8.1
        (58.0, 2.0, 28.1),
        # loss factor 29 + 29 / 2.0 = 43.5 -> 469.8 / 43.5 = 10.8
        (29.0, 2.0, 30.8),
        # loss factor 29 + 29 / 0.5 = 87   -> 469.8 / 87   = 5.4
        (29.0, 0.5, 25.4),
        # u_v = 0: the wind term vanishes
        (0.0, 10.0, 36.2),
    ],
)
def test_u_v_and_wind_speed(u_v, wind_speed, expected):
    result = pvsyst_cell(580.0, 20.0, wind_speed=wind_speed, u_v=u_v)
    assert result == pytest.approx(expected, rel=RTOL)


def test_wind_term_alone():
    # u_c = 0 leaves u_v / wind_speed = 58 / 2 = 29 as the entire loss factor
    result = pvsyst_cell(580.0, 20.0, wind_speed=2.0, u_c=0.0, u_v=58.0)
    assert result == pytest.approx(36.2, rel=RTOL)


def test_wind_term_adds_to_constant_loss_factor():
    via_wind = pvsyst_cell(580.0, 20.0, wind_speed=1.0, u_c=29.0, u_v=29.0)
    via_constant = pvsyst_cell(580.0, 20.0, u_c=58.0, u_v=0.0)
    assert via_wind == pytest.approx(28.1, rel=RTOL)
    assert via_wind == pytest.approx(via_constant, rel=RTOL)


def test_wind_speed_is_irrelevant_without_wind_coefficient():
    reference = pvsyst_cell(580.0, 20.0, wind_speed=1.0, u_v=0.0)
    for wind_speed in (0.1, 2.0, 10.0, 100.0):
        result = pvsyst_cell(580.0, 20.0, wind_speed=wind_speed, u_v=0.0)
        assert result == pytest.approx(reference, rel=RTOL)


# ---------------------------------------------------------------------------
# numpy array inputs
# ---------------------------------------------------------------------------

def test_numpy_array_irradiance():
    poa_global = np.array([0.0, 580.0, 1160.0, 2900.0])
    result = pvsyst_cell(poa_global, 20.0)
    assert isinstance(result, np.ndarray)
    assert result.shape == (4,)
    expected = np.array([20.0, 36.2, 52.4, 101.0])
    assert result == pytest.approx(expected, rel=RTOL)


def test_numpy_array_air_temperature():
    temp_air = np.array([-10.0, 0.0, 20.0])
    result = pvsyst_cell(580.0, temp_air)
    assert result == pytest.approx(np.array([6.2, 16.2, 36.2]), rel=RTOL)


def test_numpy_2d_arrays():
    poa_global = np.array([[0.0, 580.0], [1160.0, 2900.0]])
    temp_air = np.array([[0.0, 10.0], [20.0, 30.0]])
    result = pvsyst_cell(poa_global, temp_air)
    assert result.shape == (2, 2)
    expected = np.array([[0.0, 26.2], [52.4, 111.0]])
    assert result == pytest.approx(expected, rel=RTOL)


def test_numpy_array_wind_speed():
    wind_speed = np.array([0.5, 1.0, 2.0])
    # loss factors 87, 58, 43.5 -> rises 5.4, 8.1, 10.8
    result = pvsyst_cell(580.0, 20.0, wind_speed=wind_speed, u_v=29.0)
    assert result == pytest.approx(np.array([25.4, 28.1, 30.8]), rel=RTOL)


def test_numpy_array_wind_speed_and_wind_coefficient():
    wind_speed = np.array([0.5, 1.0, 2.0])
    u_v = np.array([58.0, 29.0, 14.5])
    # loss factors 29 + 58/0.5 = 145, 29 + 29/1 = 58, 29 + 14.5/2 = 36.25
    # rises 469.8/145 = 3.24, 469.8/58 = 8.1, 469.8/36.25 = 12.96
    result = pvsyst_cell(580.0, 20.0, wind_speed=wind_speed, u_v=u_v)
    assert result == pytest.approx(np.array([23.24, 28.1, 32.96]), rel=RTOL)


def test_numpy_array_loss_and_efficiency_parameters():
    u_c = np.array([29.0, 58.0])
    module_efficiency = np.array([0.1, 0.0])
    alpha_absorption = np.array([0.9, 0.5])
    result = pvsyst_cell(
        580.0, 20.0, u_c=u_c,
        module_efficiency=module_efficiency,
        alpha_absorption=alpha_absorption,
    )
    # element 0: 580 * 0.9 * 0.9 / 29 = 16.2
    # element 1: 580 * 0.5 * 1.0 / 58 = 5.0
    assert result == pytest.approx(np.array([36.2, 25.0]), rel=RTOL)
