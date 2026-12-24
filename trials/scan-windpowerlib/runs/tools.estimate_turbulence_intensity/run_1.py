import numpy as np
import pytest

from windpowerlib.tools import estimate_turbulence_intensity


@pytest.mark.parametrize(
    "height, roughness_length, expected",
    [
        # 1 / ln(10 / 1) = 1 / 2.302585092994046 = 0.4342944819
        (10.0, 1.0, 0.4342944819),
        # 1 / ln(10 / 0.1) = 1 / 4.605170185988092 = 0.2171472410
        (10.0, 0.1, 0.2171472410),
        # 1 / ln(100 / 0.1) = 1 / 6.907755278982137 = 0.1447648273
        (100.0, 0.1, 0.1447648273),
        # 1 / ln(100 / 0.01) = 1 / 9.210340371976184 = 0.1085736205
        (100.0, 0.01, 0.1085736205),
        # 1 / ln(10 / 0.5) = 1 / ln(20) = 1 / 2.995732273553991 = 0.3338082007
        (10.0, 0.5, 0.3338082007),
        # 1 / ln(80 / 0.03) = 1 / 7.888584531993863 = 0.1267654541
        (80.0, 0.03, 0.1267654541),
    ],
)
def test_scalar_values(height, roughness_length, expected):
    result = estimate_turbulence_intensity(height, roughness_length)
    assert result == pytest.approx(expected, rel=1e-8)


def test_natural_logarithm_is_used():
    # h / z0 = e^5, so TI = 1 / ln(e^5) = 1 / 5 = 0.2
    result = estimate_turbulence_intensity(np.exp(5.0) * 0.2, 0.2)
    assert result == pytest.approx(0.2, rel=1e-12)


def test_result_is_fraction_not_percent():
    # h / z0 = e^10, so TI = 1 / 10 = 0.1 (not 10 %)
    result = estimate_turbulence_intensity(np.exp(10.0) * 0.01, 0.01)
    assert result == pytest.approx(0.1, rel=1e-12)


def test_integer_inputs():
    # 1 / ln(100 / 1) = 1 / 4.605170185988092 = 0.2171472410
    result = estimate_turbulence_intensity(100, 1)
    assert result == pytest.approx(0.2171472410, rel=1e-8)


def test_numpy_array_roughness_length():
    roughness_length = np.array([1.0, 0.1, 0.01])
    result = estimate_turbulence_intensity(100.0, roughness_length)
    # 1 / ln(100 / 1) = 1 / 4.605170185988092 = 0.2171472410
    # 1 / ln(100 / 0.1) = 1 / 6.907755278982137 = 0.1447648273
    # 1 / ln(100 / 0.01) = 1 / 9.210340371976184 = 0.1085736205
    expected = np.array([0.2171472410, 0.1447648273, 0.1085736205])
    assert result.shape == roughness_length.shape
    np.testing.assert_allclose(result, expected, rtol=1e-8)


def test_depends_only_on_height_to_roughness_ratio():
    # both ratios are 1000: 1 / ln(1000) = 0.1447648273
    first = estimate_turbulence_intensity(100.0, 0.1)
    second = estimate_turbulence_intensity(50.0, 0.05)
    assert first == pytest.approx(0.1447648273, rel=1e-8)
    assert second == pytest.approx(0.1447648273, rel=1e-8)
