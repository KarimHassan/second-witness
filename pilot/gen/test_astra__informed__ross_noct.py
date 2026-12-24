# generated: astra / informed / ross-noct
import numpy as np
import pytest

from pvlib.temperature import ross


@pytest.mark.parametrize(
    "poa_global, temp_air, noct, expected",
    [
        (800, 20, 45, 45.0),  # 20 + (45 - 20) / 80 * (800 * 0.1) = 45
        (800, 20, 48, 48.0),  # 20 + (48 - 20) / 80 * (800 * 0.1) = 48
        (1000, 25, 45, 56.25),  # 25 + (45 - 20) / 80 * (1000 * 0.1) = 56.25
        (400, 15, 50, 30.0),  # 15 + (50 - 20) / 80 * (400 * 0.1) = 30
        (200, -10, 44, -4.0),  # -10 + (44 - 20) / 80 * (200 * 0.1) = -4
        (1200, 35, 46, 74.0),  # 35 + (46 - 20) / 80 * (1200 * 0.1) = 74
        (625, 12.5, 45.6, 32.5),  # 12.5 + (45.6 - 20) / 80 * (625 * 0.1) = 32.5
        (0, 18, 45, 18.0),  # 18 + (45 - 20) / 80 * (0 * 0.1) = 18
        (900, 27, 20, 27.0),  # 27 + (20 - 20) / 80 * (900 * 0.1) = 27
    ],
)
def test_ross_noct(poa_global, temp_air, noct, expected):
    actual = ross(poa_global, temp_air, noct=noct)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "poa_global, temp_air, k, expected",
    [
        (1000, 25, 0.02, 45.0),  # 25 + 0.02 * 1000 = 45
        (1000, 25, 0.0208, 45.8),  # 25 + 0.0208 * 1000 = 45.8
        (1000, 25, 0.026, 51.0),  # 25 + 0.026 * 1000 = 51
        (1000, 25, 0.0342, 59.2),  # 25 + 0.0342 * 1000 = 59.2
        (1000, 25, 0.0455, 70.5),  # 25 + 0.0455 * 1000 = 70.5
        (1000, 25, 0.0538, 78.8),  # 25 + 0.0538 * 1000 = 78.8
        (1000, 25, 0.0563, 81.3),  # 25 + 0.0563 * 1000 = 81.3
        (800, 20, 0.03125, 45.0),  # 20 + 0.03125 * 800 = 45
        (250, -10, 0.026, -3.5),  # -10 + 0.026 * 250 = -3.5
        (0, 12.5, 0.0342, 12.5),  # 12.5 + 0.0342 * 0 = 12.5
        (850, 17, 0.0, 17.0),  # 17 + 0 * 850 = 17
    ],
)
def test_ross_k(poa_global, temp_air, k, expected):
    actual = ross(poa_global, temp_air, k=k)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_ross_noct_array_inputs():
    poa_global = np.array([0, 200, 400, 800, 1000])
    temp_air = np.array([-5, 0, 10, 20, 30])
    expected = np.array([
        -5.0,  # -5 + (44 - 20) / 80 * (0 * 0.1) = -5
        6.0,  # 0 + (44 - 20) / 80 * (200 * 0.1) = 6
        22.0,  # 10 + (44 - 20) / 80 * (400 * 0.1) = 22
        44.0,  # 20 + (44 - 20) / 80 * (800 * 0.1) = 44
        60.0,  # 30 + (44 - 20) / 80 * (1000 * 0.1) = 60
    ])
    actual = ross(poa_global, temp_air, noct=44)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_ross_k_array_inputs():
    poa_global = np.array([0, 200, 400, 800, 1000])
    temp_air = np.array([-5, 0, 10, 20, 30])
    expected = np.array([
        -5.0,  # -5 + 0.0342 * 0 = -5
        6.84,  # 0 + 0.0342 * 200 = 6.84
        23.68,  # 10 + 0.0342 * 400 = 23.68
        47.36,  # 20 + 0.0342 * 800 = 47.36
        64.2,  # 30 + 0.0342 * 1000 = 64.2
    ])
    actual = ross(poa_global, temp_air, k=0.0342)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "noct, k",
    [
        (36, 0.02),  # (36 - 20) / 800 = 0.02
        (44, 0.03),  # (44 - 20) / 800 = 0.03
        (45, 0.03125),  # (45 - 20) / 800 = 0.03125
        (52, 0.04),  # (52 - 20) / 800 = 0.04
    ],
)
def test_ross_equivalent_noct_and_k(noct, k):
    poa_global = np.array([0, 100, 400, 800, 1000, 1200])
    temp_air = 23.5
    from_noct = ross(poa_global, temp_air, noct=noct)
    from_k = ross(poa_global, temp_air, k=k)
    np.testing.assert_allclose(from_noct, from_k, rtol=1e-12, atol=1e-12)


def test_ross_requires_noct_or_k():
    with pytest.raises(ValueError):
        ross(800, 20)


@pytest.mark.parametrize("k", [0.0, 0.03125])
def test_ross_rejects_both_noct_and_k(k):
    with pytest.raises(ValueError):
        ross(800, 20, noct=45, k=k)
