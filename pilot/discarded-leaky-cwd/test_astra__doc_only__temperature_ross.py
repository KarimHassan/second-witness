# generated: astra / doc-only / temperature.ross
import numpy as np
import pytest

from pvlib.temperature import ross


@pytest.mark.parametrize(
    "poa_global, temp_air, noct, expected",
    [
        (800, 20, 45, 45.0),       # 20 + (45 - 20) / 80 * 80 = 45
        (800, 20, 50, 50.0),       # 20 + (50 - 20) / 80 * 80 = 50
        (1000, 25, 45, 56.25),     # 25 + (45 - 20) / 80 * 100 = 56.25
        (400, 15, 48, 29.0),       # 15 + (48 - 20) / 80 * 40 = 29
        (200, -10, 40, -5.0),      # -10 + (40 - 20) / 80 * 20 = -5
        (0, 32, 45, 32.0),         # 32 + (45 - 20) / 80 * 0 = 32
        (1200, 35, 52, 83.0),      # 35 + (52 - 20) / 80 * 120 = 83
        (625, 12.5, 42.4, 30.0),   # 12.5 + (42.4 - 20) / 80 * 62.5 = 30
        (1000, 25, 20, 25.0),      # 25 + (20 - 20) / 80 * 100 = 25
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
    # The tabulated k values are in K m²/W, so irradiance remains in W/m².
    result = ross(1000, 25, k=k)
    assert result == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "poa_global, temp_air, k, expected",
    [
        (0, -8, 0.0342, -8.0),       # -8 + 0.0342 * 0 = -8
        (800, 20, 0.03125, 45.0),    # 20 + 0.03125 * 800 = 45
        (400, 10, 0.026, 20.4),      # 10 + 0.026 * 400 = 20.4
        (125, -15, 0.0208, -12.4),   # -15 + 0.0208 * 125 = -12.4
        (750.5, 18.25, 0.02, 33.26), # 18.25 + 0.02 * 750.5 = 33.26
        (1200, 35, 0.0455, 89.6),    # 35 + 0.0455 * 1200 = 89.6
        (900, 27, 0.0, 27.0),        # 27 + 0 * 900 = 27
    ],
)
def test_ross_k(poa_global, temp_air, k, expected):
    result = ross(poa_global, temp_air, k=k)
    assert result == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_ross_noct_array_inputs():
    poa_global = np.array([0, 200, 400, 800, 1000])
    temp_air = np.array([-5, 0, 10, 20, 30])
    expected = np.array([
        -5.0,   # -5 + (44 - 20) / 80 * 0 = -5
        6.0,    # 0 + (44 - 20) / 80 * 20 = 6
        22.0,   # 10 + (44 - 20) / 80 * 40 = 22
        44.0,   # 20 + (44 - 20) / 80 * 80 = 44
        60.0,   # 30 + (44 - 20) / 80 * 100 = 60
    ])
    result = ross(poa_global, temp_air, noct=44)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_ross_k_array_inputs():
    poa_global = np.array([0, 125, 500, 800, 1000])
    temp_air = np.array([12.5, -10, 15, 20, 30])
    expected = np.array([
        12.5,   # 12.5 + 0.0342 * 0 = 12.5
        -5.725, # -10 + 0.0342 * 125 = -5.725
        32.1,   # 15 + 0.0342 * 500 = 32.1
        47.36,  # 20 + 0.0342 * 800 = 47.36
        64.2,   # 30 + 0.0342 * 1000 = 64.2
    ])
    result = ross(poa_global, temp_air, k=0.0342)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_ross_equivalent_noct_and_k():
    # At nominal conditions, k = (NOCT - 20) / 800 = (46 - 20) / 800.
    k = 0.0325  # (46 - 20) / 800 = 0.0325 K m²/W
    poa_global = np.array([0, 100, 400, 800, 1100])
    expected = np.array([
        17.0,   # 17 + 0.0325 * 0 = 17
        20.25,  # 17 + 0.0325 * 100 = 20.25
        30.0,   # 17 + 0.0325 * 400 = 30
        43.0,   # 17 + 0.0325 * 800 = 43
        52.75,  # 17 + 0.0325 * 1100 = 52.75
    ])
    result_noct = ross(poa_global, 17, noct=46)
    result_k = ross(poa_global, 17, k=k)
    np.testing.assert_allclose(result_noct, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result_k, expected, rtol=1e-12, atol=1e-12)


def test_ross_requires_noct_or_k():
    with pytest.raises(ValueError):
        ross(800, 20)
