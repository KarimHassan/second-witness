import numpy as np
import pytest

from windpowerlib.tools import estimate_turbulence_intensity


def test_hub_height_100m_roughness_0_1m():
    # ln(100 / 0.1) = ln(1000) = 6.907755279; 1 / 6.907755279 = 0.144764827
    result = estimate_turbulence_intensity(100.0, 0.1)
    assert result == pytest.approx(0.144764827, rel=1e-6)


def test_height_10m_roughness_0_1m():
    # ln(10 / 0.1) = ln(100) = 4.605170186; 1 / 4.605170186 = 0.217147241
    result = estimate_turbulence_intensity(10.0, 0.1)
    assert result == pytest.approx(0.217147241, rel=1e-6)


def test_height_80m_roughness_0_03m():
    # ln(80 / 0.03) = ln(2666.666667) = 7.888584532; 1 / 7.888584532 = 0.126765454
    result = estimate_turbulence_intensity(80.0, 0.03)
    assert result == pytest.approx(0.126765454, rel=1e-6)


def test_ratio_e_gives_unity():
    # ln(e / 1) = 1; 1 / 1 = 1
    result = estimate_turbulence_intensity(np.e, 1.0)
    assert result == pytest.approx(1.0, rel=1e-12)


def test_ratio_e_squared_gives_one_half():
    # h = 0.5 * e^2, z0 = 0.5; ln(h / z0) = 2; 1 / 2 = 0.5
    result = estimate_turbulence_intensity(0.5 * np.e ** 2, 0.5)
    assert result == pytest.approx(0.5, rel=1e-12)


def test_array_of_roughness_lengths():
    # ln(100 / 0.0002) = ln(500000) = 13.122363377; 1 / 13.122363377 = 0.076205785
    # ln(100 / 0.03) = ln(3333.333333) = 8.111728083; 1 / 8.111728083 = 0.123278294
    # ln(100 / 1) = ln(100) = 4.605170186; 1 / 4.605170186 = 0.217147241
    z0 = np.array([0.0002, 0.03, 1.0])
    expected = np.array([0.076205785, 0.123278294, 0.217147241])
    result = estimate_turbulence_intensity(100.0, z0)
    assert np.shape(result) == (3,)
    np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_depends_only_on_height_to_roughness_ratio():
    # 50 / 0.05 = 1000 and 200 / 0.2 = 1000; 1 / ln(1000) = 0.144764827
    low = estimate_turbulence_intensity(50.0, 0.05)
    high = estimate_turbulence_intensity(200.0, 0.2)
    assert low == pytest.approx(0.144764827, rel=1e-6)
    assert high == pytest.approx(0.144764827, rel=1e-6)
