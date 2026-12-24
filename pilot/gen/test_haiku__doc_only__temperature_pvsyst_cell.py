# generated: haiku / doc-only / temperature.pvsyst_cell
import numpy as np
import pytest

from pvlib.temperature import pvsyst_cell


def test_docstring_example_freestanding_default_efficiency():
    # T = 10 + 0.9*1000*(1-0.1)/29 = 10 + 810/29 = 10 + 27.93103448275862 = 37.93103448275862
    result = pvsyst_cell(1000, 10, u_c=29.0, u_v=0.0, module_efficiency=0.1, alpha_absorption=0.9)
    assert result == pytest.approx(37.93103448275862, rel=1e-12)


def test_zero_irradiance_returns_air_temperature():
    # E = 0 -> T = Ta + 0 = 25
    result = pvsyst_cell(0, 25, u_c=29.0, u_v=0.0)
    assert result == pytest.approx(25.0, abs=1e-12)


def test_insulated_mounting_known_value():
    # alpha*E*(1-eta) = 0.9*800*0.85 = 612
    # denominator U_c + U_v*WS = 15 + 0*1 = 15
    # T = 20 + 612/15 = 20 + 40.8 = 60.8
    result = pvsyst_cell(800, 20, wind_speed=1.0, u_c=15.0, u_v=0.0,
                         module_efficiency=0.15, alpha_absorption=0.9)
    assert result == pytest.approx(60.8, rel=1e-12)


def test_wind_term_contributes_to_denominator():
    # alpha*E*(1-eta) = 0.9*1000*0.9 = 810
    # denominator = 20 + 5*4 = 40
    # T = 0 + 810/40 = 20.25
    result = pvsyst_cell(1000, 0, wind_speed=4.0, u_c=20.0, u_v=5.0,
                         module_efficiency=0.1, alpha_absorption=0.9)
    assert result == pytest.approx(20.25, rel=1e-12)


def test_zero_wind_speed_ignores_u_v():
    # denominator = 20 + 5*0 = 20
    # T = 0 + 810/20 = 40.5
    result = pvsyst_cell(1000, 0, wind_speed=0.0, u_c=20.0, u_v=5.0,
                         module_efficiency=0.1, alpha_absorption=0.9)
    assert result == pytest.approx(40.5, rel=1e-12)


def test_wind_term_with_nonzero_wind_known_value():
    # alpha*E*(1-eta) = 810
    # denominator = 29 + 1*10 = 39
    # T = 10 + 810/39 = 10 + 20.76923076923077 = 30.76923076923077
    result = pvsyst_cell(1000, 10, wind_speed=10.0, u_c=29.0, u_v=1.0,
                         module_efficiency=0.1, alpha_absorption=0.9)
    assert result == pytest.approx(30.76923076923077, rel=1e-12)


def test_higher_wind_speed_lowers_cell_temperature():
    # With U_v > 0, denominator increases with WS, so T decreases with WS.
    t_calm = pvsyst_cell(1000, 20, wind_speed=0.0, u_c=29.0, u_v=1.0)
    t_windy = pvsyst_cell(1000, 20, wind_speed=5.0, u_c=29.0, u_v=1.0)
    assert t_windy < t_calm


def test_linear_in_air_temperature():
    # Output shifts by exactly the change in Ta: 25 - 10 = 15 -> 15 - 10 = 5 difference
    t10 = pvsyst_cell(1000, 10, u_c=29.0)
    t15 = pvsyst_cell(1000, 15, u_c=29.0)
    assert t15 - t10 == pytest.approx(5.0, rel=1e-12)


def test_temperature_rise_linear_in_irradiance():
    # rise(E) = alpha*E*(1-eta)/U_c, so rise(1000)=810/29, rise(500)=405/29, rise(1000)=2*rise(500)
    ta = 10.0
    rise_1000 = pvsyst_cell(1000, ta, u_c=29.0) - ta
    rise_500 = pvsyst_cell(500, ta, u_c=29.0) - ta
    assert rise_1000 == pytest.approx(2 * rise_500, rel=1e-12)
    assert rise_500 == pytest.approx(405 / 29, rel=1e-12)


def test_efficiency_zero_and_nonzero():
    # alpha=1, E=1000, U_c=29, Ta=0
    # eta=0:   T = 1000*1/29 = 34.48275862068966
    # eta=0.2: T = 1000*0.8/29 = 800/29 = 27.586206896551722
    t_eta0 = pvsyst_cell(1000, 0, u_c=29.0, module_efficiency=0.0, alpha_absorption=1.0)
    t_eta20 = pvsyst_cell(1000, 0, u_c=29.0, module_efficiency=0.2, alpha_absorption=1.0)
    assert t_eta0 == pytest.approx(1000 / 29, rel=1e-12)
    assert t_eta20 == pytest.approx(800 / 29, rel=1e-12)


def test_absorption_scales_temperature_rise():
    # alpha=0.5, eta=0.1, E=1000, U_c=29, Ta=0
    # T = 0.5*1000*0.9/29 = 450/29 = 15.517241379310345
    result = pvsyst_cell(1000, 0, u_c=29.0, module_efficiency=0.1, alpha_absorption=0.5)
    assert result == pytest.approx(450 / 29, rel=1e-12)


def test_array_inputs_elementwise():
    # Default params: alpha*(1-eta)=0.9*0.9=0.81, U_c=29, WS=1, U_v=0
    # T = Ta + 0.81*E/29
    # E=[0,500,1000], Ta=[0,10,20]
    # T = [0, 10+405/29, 20+810/29]
    #   = [0, 23.96551724137931, 47.93103448275862]
    poa = np.array([0.0, 500.0, 1000.0])
    ta = np.array([0.0, 10.0, 20.0])
    result = pvsyst_cell(poa, ta, u_c=29.0, u_v=0.0)
    expected = np.array([0.0, 10 + 405 / 29, 20 + 810 / 29])
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_negative_air_temperature_supported():
    # T = -10 + 810/29 = -10 + 27.93103448275862 = 17.93103448275862
    result = pvsyst_cell(1000, -10, u_c=29.0)
    assert result == pytest.approx(-10 + 810 / 29, rel=1e-12)
