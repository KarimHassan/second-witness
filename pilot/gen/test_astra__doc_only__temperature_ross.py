# generated: astra / doc-only / temperature.ross
import numpy as np
import pytest

from pvlib.temperature import ross


@pytest.mark.parametrize(
    "poa_global, temp_air, noct, expected",
    [
        (800, 20, 45, 45.0),  # 20 + (45 - 20) / 80 * 80 = 45
        (800, 20, 48, 48.0),  # 20 + (48 - 20) / 80 * 80 = 48
        (1000, 25, 45, 56.25),  # 25 + (45 - 20) / 80 * 100 = 56.25
        (400, 15, 46, 28.0),  # 15 + (46 - 20) / 80 * 40 = 28
        (0, 32, 50, 32.0),  # 32 + (50 - 20) / 80 * 0 = 32
        (600, -10, 44, 8.0),  # -10 + (44 - 20) / 80 * 60 = 8
        (1200, 35, 50, 80.0),  # 35 + (50 - 20) / 80 * 120 = 80
        (750.5, 12.5, 42.4, 33.514),  # 12.5 + (42.4 - 20) / 80 * 75.05 = 33.514
        (900, 18, 20, 18.0),  # 18 + (20 - 20) / 80 * 90 = 18
    ],
)
def test_ross_noct(poa_global, temp_air, noct, expected):
    # 1 W/m² = 0.1 mW/cm², so S = poa_global / 10.
    result = ross(poa_global, temp_air, noct=noct)
    assert result == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "k, expected",
    [
        (0.0200, 45.0),  # 25 + 0.0200 * 1000 = 45
        (0.0208, 45.8),  # 25 + 0.0208 * 1000 = 45.8
        (0.0260, 51.0),  # 25 + 0.0260 * 1000 = 51
        (0.0342, 59.2),  # 25 + 0.0342 * 1000 = 59.2
        (0.0455, 70.5),  # 25 + 0.0455 * 1000 = 70.5
        (0.0538, 78.8),  # 25 + 0.0538 * 1000 = 78.8
        (0.0563, 81.3),  # 25 + 0.0563 * 1000 = 81.3
    ],
)
def test_ross_documented_mounting_coefficients(k, expected):
    # The tabulated k values have units K·m²/W, so use irradiance in W/m².
    result = ross(1000, 25, k=k)
    assert result == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "poa_global, temp_air, k, expected",
    [
        (0, -5, 0.0342, -5.0),  # -5 + 0.0342 * 0 = -5
        (800, 20, 0.03125, 45.0),  # 20 + 0.03125 * 800 = 45
        (250, -12, 0.0208, -6.8),  # -12 + 0.0208 * 250 = -6.8
        (625.5, 18.25, 0.026, 34.513),  # 18.25 + 0.026 * 625.5 = 34.513
        (1200, 30, 0.0455, 84.6),  # 30 + 0.0455 * 1200 = 84.6
        (1000, 22, 0.0, 22.0),  # 22 + 0 * 1000 = 22
    ],
)
def test_ross_coefficient(poa_global, temp_air, k, expected):
    result = ross(poa_global, temp_air, k=k)
    assert result == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_ross_noct_array_inputs():
    poa_global = np.array([0, 200, 400, 800, 1000])
    temp_air = np.array([-5, 0, 10, 20, 30])
    expected = np.array([
        -5.0,  # -5 + (44 - 20) / 80 * 0 = -5
        6.0,  # 0 + (44 - 20) / 80 * 20 = 6
        22.0,  # 10 + (44 - 20) / 80 * 40 = 22
        44.0,  # 20 + (44 - 20) / 80 * 80 = 44
        60.0,  # 30 + (44 - 20) / 80 * 100 = 60
    ])
    result = ross(poa_global, temp_air, noct=44)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_ross_coefficient_array_inputs():
    poa_global = np.array([0, 100, 500, 800, 1100])
    temp_air = np.array([5, -10, 15, 25, 32])
    expected = np.array([
        5.0,  # 5 + 0.0342 * 0 = 5
        -6.58,  # -10 + 0.0342 * 100 = -6.58
        32.1,  # 15 + 0.0342 * 500 = 32.1
        52.36,  # 25 + 0.0342 * 800 = 52.36
        69.62,  # 32 + 0.0342 * 1100 = 69.62
    ])
    result = ross(poa_global, temp_air, k=0.0342)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_ross_equivalent_noct_and_coefficient():
    # k = (NOCT - 20) / 800 = (46 - 20) / 800 = 0.0325 K·m²/W.
    poa_global = np.array([0, 200, 600, 800, 1000])
    expected = np.array([
        17.0,  # 17 + 0.0325 * 0 = 17
        23.5,  # 17 + 0.0325 * 200 = 23.5
        36.5,  # 17 + 0.0325 * 600 = 36.5
        43.0,  # 17 + 0.0325 * 800 = 43
        49.5,  # 17 + 0.0325 * 1000 = 49.5
    ])
    result_noct = ross(poa_global, 17, noct=46)
    result_k = ross(poa_global, 17, k=0.0325)
    np.testing.assert_allclose(result_noct, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result_k, expected, rtol=1e-12, atol=1e-12)


def test_ross_requires_noct_or_coefficient():
    with pytest.raises(ValueError):
        ross(800, 20)
