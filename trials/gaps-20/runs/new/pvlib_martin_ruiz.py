import numpy as np
import pytest

from pvlib.iam import martin_ruiz


# IAM = (1 - exp(-cos(aoi)/a_r)) / (1 - exp(-1/a_r))
# For a_r = 0.16: 1/a_r = 6.25, exp(-6.25) = 0.001930454,
# so the denominator is 0.998069546.


@pytest.mark.parametrize("aoi, expected", [
    # cos = 1, so numerator equals denominator -> 1
    (0.0, 1.0),
    # cos(30)/0.16 = 5.412659; exp(-5.412659) = 0.004459767
    # (1 - 0.004459767) / 0.998069546 = 0.997465795
    (30.0, 0.997465795),
    # cos(45)/0.16 = 4.419417; exp(-4.419417) = 0.012041246
    # (1 - 0.012041246) / 0.998069546 = 0.989869651
    (45.0, 0.989869651),
    # cos(60)/0.16 = 3.125; exp(-3.125) = 0.043936934
    # (1 - 0.043936934) / 0.998069546 = 0.957912272
    (60.0, 0.957912272),
    # cos(75)/0.16 = 1.617619; exp(-1.617619) = 0.198370450
    # (1 - 0.198370450) / 0.998069546 = 0.803180053
    (75.0, 0.803180053),
])
def test_default_a_r_reference_values(aoi, expected):
    assert martin_ruiz(aoi) == pytest.approx(expected, rel=1e-7)


def test_explicit_default_matches_reference():
    # same arithmetic as the 60 degree case above: 0.957912272
    assert martin_ruiz(60.0, a_r=0.16) == pytest.approx(0.957912272, rel=1e-7)


def test_low_a_r():
    # 1/0.08 = 12.5; cos(60)/0.08 = 6.25
    # (1 - 0.001930454) / (1 - 0.000003727) = 0.998073266
    result = martin_ruiz(60.0, a_r=0.08)
    assert result == pytest.approx(0.998073266, rel=1e-7)


def test_high_a_r():
    # 1/0.25 = 4; cos(60)/0.25 = 2
    # (1 - e^-2) / (1 - e^-4) = 1 / (1 + e^-2)
    # = 1 / 1.135335283 = 0.880797078
    result = martin_ruiz(60.0, a_r=0.25)
    assert result == pytest.approx(0.880797078, rel=1e-7)


def test_ninety_degrees_is_zero():
    # cos(90) = 0 -> 1 - exp(0) = 0
    assert martin_ruiz(90.0) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("aoi", [90.001, 100.0, 135.0, 180.0])
def test_above_ninety_is_zero(aoi):
    # documented: iam is constrained to 0.0 outside 0 <= aoi <= 90
    assert martin_ruiz(aoi) == 0.0


@pytest.mark.parametrize("aoi", [-0.5, -30.0, -89.0, -120.0])
def test_negative_aoi_is_zero(aoi):
    # documented: iam is constrained to 0.0 outside 0 <= aoi <= 90
    assert martin_ruiz(aoi) == 0.0


def test_array_input():
    aoi = np.array([0.0, 30.0, 60.0, 90.0, 120.0])
    # values from the arithmetic above; 90 and 120 degrees give 0
    expected = np.array([1.0, 0.997465795, 0.957912272, 0.0, 0.0])
    result = martin_ruiz(aoi)
    assert result.shape == aoi.shape
    np.testing.assert_allclose(result, expected, rtol=1e-7, atol=1e-12)


def test_two_dimensional_input():
    aoi = np.array([[0.0, 45.0], [75.0, 150.0]])
    # values from the arithmetic above; 150 degrees gives 0
    expected = np.array([[1.0, 0.989869651], [0.803180053, 0.0]])
    result = martin_ruiz(aoi)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-7, atol=1e-12)


def test_monotonically_decreasing_in_range():
    # cos(aoi) decreases on [0, 90], so the numerator does too
    result = martin_ruiz(np.linspace(0.0, 90.0, 91))
    assert np.all(np.diff(result) < 0)
