import numpy as np
import pytest

from fluids.compressible import isothermal_work_compression

# Molar gas constant, J/mol/K (exact SI value, CODATA 2018). It reproduces the
# documented example.
R = 8.31446261815324
REL = 1e-8


def test_documented_example():
    # 1 * R * 300 * ln(1e6/1e5) = 2494.338785446 * 2.302585092994 = 5743.427304...
    result = isothermal_work_compression(1e5, 1e6, 300)
    assert result == pytest.approx(5743.427304244769, rel=REL)


def test_compression_pressure_doubling():
    # 1 * R * 300 * ln(2) = 2494.338785446 * 0.693147180560 = 1728.9439...
    expected = R * 300.0 * np.log(2.0)
    result = isothermal_work_compression(1e5, 2e5, 300.0)
    assert result == pytest.approx(expected, rel=REL)
    assert result > 0


def test_expansion_is_negative():
    # 1 * R * 300 * ln(1e5/1e6) = 2494.338785446 * (-2.302585092994) = -5743.427304...
    result = isothermal_work_compression(1e6, 1e5, 300.0)
    assert result == pytest.approx(-5743.427304244769, rel=REL)


def test_compressibility_factor():
    # 0.9 * R * 350 * ln(5e5/1e5) = 0.9 * 2910.061916354 * 1.609437912434
    expected = 0.9 * R * 350.0 * np.log(5.0)
    result = isothermal_work_compression(1e5, 5e5, 350.0, Z=0.9)
    assert result == pytest.approx(expected, rel=REL)


def test_compressibility_factor_above_one_positional():
    # 1.2 * R * 500 * ln(3e6/1e6) = 1.2 * 4157.231309077 * 1.098612288668
    expected = 1.2 * R * 500.0 * np.log(3.0)
    result = isothermal_work_compression(1e6, 3e6, 500.0, 1.2)
    assert result == pytest.approx(expected, rel=REL)


def test_default_z_is_one():
    # Omitting Z must equal Z = 1.0
    assert isothermal_work_compression(2e5, 9e5, 320.0) == pytest.approx(
        isothermal_work_compression(2e5, 9e5, 320.0, Z=1.0), rel=REL)


def test_equal_pressures_give_zero_work():
    # Z * R * T * ln(1) = 0
    result = isothermal_work_compression(3e5, 3e5, 400.0, Z=0.95)
    assert result == pytest.approx(0.0, abs=1e-12)


def test_depends_only_on_pressure_ratio():
    # ln(4e3/1e3) = ln(4e7/1e7) = ln(4); R * 280 * ln(4)
    expected = R * 280.0 * np.log(4.0)
    assert isothermal_work_compression(1e3, 4e3, 280.0) == pytest.approx(expected, rel=REL)
    assert isothermal_work_compression(1e7, 4e7, 280.0) == pytest.approx(expected, rel=REL)


def test_linear_in_temperature():
    # R * 600 * ln(10) = 2 * 5743.427304244769 = 11486.854608489538
    result = isothermal_work_compression(1e5, 1e6, 600.0)
    assert result == pytest.approx(11486.854608489538, rel=REL)


def test_stages_sum_to_single_step():
    # ln(3e5/1e5) + ln(1e6/3e5) = ln(10), so the total is 5743.427304244769
    total = (isothermal_work_compression(1e5, 3e5, 300.0)
             + isothermal_work_compression(3e5, 1e6, 300.0))
    assert total == pytest.approx(5743.427304244769, rel=REL)
