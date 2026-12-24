import numpy as np
import pytest

from pvlib.iam import martin_ruiz


def expected_iam(cos_aoi, a_r):
    # Documented equation: (1 - exp(-cos(aoi)/a_r)) / (1 - exp(-1/a_r))
    return (1.0 - np.exp(-cos_aoi / a_r)) / (1.0 - np.exp(-1.0 / a_r))


@pytest.mark.parametrize("a_r", [0.08, 0.16, 0.25])
def test_normal_incidence_is_one(a_r):
    # cos(0) = 1, so numerator equals denominator and IAM = 1
    assert martin_ruiz(0.0, a_r) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("a_r", [0.08, 0.16, 0.25])
def test_grazing_incidence_is_zero(a_r):
    # cos(90 deg) = 0, so numerator = 1 - exp(0) = 0
    assert martin_ruiz(90.0, a_r) == pytest.approx(0.0, abs=1e-12)


def test_default_a_r_at_60_degrees():
    # (1 - exp(-0.5/0.16)) / (1 - exp(-1/0.16))
    # = (1 - exp(-3.125)) / (1 - exp(-6.25))
    # = 0.956063 / 0.998070 = 0.957912
    assert martin_ruiz(60.0) == pytest.approx(0.957912, abs=2e-6)
    assert martin_ruiz(60.0) == pytest.approx(expected_iam(0.5, 0.16),
                                              rel=1e-12)


@pytest.mark.parametrize("aoi, cos_aoi", [
    # IAM = (1 - exp(-cos/0.16)) / (1 - exp(-6.25))
    (30.0, np.sqrt(3.0) / 2.0),  # cos/0.16 = 5.412659, IAM = 0.99747
    (45.0, np.sqrt(2.0) / 2.0),  # cos/0.16 = 4.419417, IAM = 0.98987
    (75.0, (np.sqrt(6.0) - np.sqrt(2.0)) / 4.0),  # cos/0.16 = 1.617619,
                                                  # IAM = 0.80318
    (80.0, 0.17364817766693036),  # cos/0.16 = 1.085301, IAM = 0.66348
])
def test_default_a_r_several_angles(aoi, cos_aoi):
    assert martin_ruiz(aoi) == pytest.approx(expected_iam(cos_aoi, 0.16),
                                             rel=1e-12)


def test_low_a_r_at_60_degrees():
    # (1 - exp(-0.5/0.08)) / (1 - exp(-1/0.08))
    # = (1 - exp(-6.25)) / (1 - exp(-12.5))
    # = 0.998070 / 0.999996 = 0.998073
    assert martin_ruiz(60.0, a_r=0.08) == pytest.approx(0.998073, abs=2e-6)


def test_high_a_r_at_60_degrees():
    # (1 - exp(-2)) / (1 - exp(-4)) = 1 / (1 + exp(-2)) = 0.880797
    assert martin_ruiz(60.0, a_r=0.25) == pytest.approx(
        1.0 / (1.0 + np.exp(-2.0)), rel=1e-12)


@pytest.mark.parametrize("aoi", [90.001, 100.0, 135.0, 180.0])
def test_above_90_degrees_is_zero(aoi):
    # outside [0, 90] the documentation constrains IAM to 0.0
    assert martin_ruiz(aoi) == 0.0


@pytest.mark.parametrize("aoi", [-0.001, -30.0, -90.0, -120.0])
def test_negative_aoi_is_zero(aoi):
    # outside [0, 90] the documentation constrains IAM to 0.0
    assert martin_ruiz(aoi) == 0.0


def test_array_input():
    aoi = np.array([-10.0, 0.0, 60.0, 90.0, 120.0])
    # outside -> 0; aoi=0 -> 1; aoi=60 -> expected_iam(0.5, 0.16); aoi=90 -> 0
    expected = np.array([0.0, 1.0, expected_iam(0.5, 0.16), 0.0, 0.0])
    result = martin_ruiz(aoi)
    assert result.shape == aoi.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_scalar_input_gives_scalar_output():
    assert np.ndim(martin_ruiz(45.0)) == 0


def test_monotonically_decreasing_on_valid_range():
    # cos(aoi) decreases on [0, 90], so the numerator and IAM decrease too
    result = martin_ruiz(np.linspace(0.0, 90.0, 91))
    assert np.all(np.diff(result) < 0)


# NOT SETTLED: A missing AOI (NaN) could give NaN under the equation or 0.0 under the "outside the interval" rule; should NaN propagate (which I would expect)?
