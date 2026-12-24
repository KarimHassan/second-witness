import numpy as np
import pytest

from windpowerlib.tools import estimate_turbulence_intensity


def test_ratio_of_e_gives_unity():
    # h / z0 = e, TI = 1 / ln(e) = 1 / 1 = 1
    result = estimate_turbulence_intensity(10.0, 10.0 / np.e)
    assert result == pytest.approx(1.0, rel=1e-12)


def test_ratio_of_e_squared_gives_one_half():
    # h / z0 = e^2, TI = 1 / ln(e^2) = 1 / 2 = 0.5
    result = estimate_turbulence_intensity(100.0, 100.0 / np.e**2)
    assert result == pytest.approx(0.5, rel=1e-12)


def test_hub_height_100_m_roughness_0_1_m():
    # TI = 1 / ln(100 / 0.1) = 1 / ln(1000) = 1 / 6.907755278982137
    result = estimate_turbulence_intensity(100.0, 0.1)
    assert result == pytest.approx(0.14476482730108395, rel=1e-12)


def test_hub_height_100_m_roughness_0_01_m():
    # TI = 1 / ln(100 / 0.01) = 1 / ln(10000) = 1 / 9.210340371976184
    result = estimate_turbulence_intensity(100.0, 0.01)
    assert result == pytest.approx(0.10857362047581296, rel=1e-12)


def test_height_10_m_roughness_1_m():
    # TI = 1 / ln(10 / 1) = 1 / 2.302585092994046
    result = estimate_turbulence_intensity(10.0, 1.0)
    assert result == pytest.approx(0.4342944819032518, rel=1e-12)


def test_integer_inputs():
    # TI = 1 / ln(100 / 1) = 1 / 4.605170185988092
    result = estimate_turbulence_intensity(100, 1)
    assert result == pytest.approx(0.2171472409516259, rel=1e-12)


def test_depends_only_on_height_to_roughness_ratio():
    # 50 / 0.05 = 200 / 0.2 = 1000, TI = 1 / ln(1000)
    low = estimate_turbulence_intensity(50.0, 0.05)
    high = estimate_turbulence_intensity(200.0, 0.2)
    assert low == pytest.approx(0.14476482730108395, rel=1e-12)
    assert high == pytest.approx(0.14476482730108395, rel=1e-12)


def test_array_of_roughness_lengths():
    roughness_length = np.array([1.0, 0.1, 0.01])
    result = estimate_turbulence_intensity(100.0, roughness_length)
    expected = np.array([
        0.2171472409516259,   # 1 / ln(100) = 1 / 4.605170185988092
        0.14476482730108395,  # 1 / ln(1000) = 1 / 6.907755278982137
        0.10857362047581296,  # 1 / ln(10000) = 1 / 9.210340371976184
    ])
    assert np.shape(result) == (3,)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_array_input_is_not_modified():
    roughness_length = np.array([0.1, 0.01])
    estimate_turbulence_intensity(100.0, roughness_length)
    np.testing.assert_array_equal(roughness_length, np.array([0.1, 0.01]))
