# generated: haiku / undocumented / passias-term4
import numpy as np
import pytest

from pvlib.shading import masking_angle_passias


# Note: pandas Series input is not tested here because this file may use
# only pytest and numpy.


def test_zero_tilt_has_no_masking():
    # Flat rows cannot shade one another, so the masking angle at tilt 0
    # must be 0. The implementation's comment states that beta=0 is meant
    # to produce 0. Hand-evaluating the formula at beta=0 gives X*ln(X) in
    # radians (about 79 degrees at gcr=0.5), because arctan(+/-inf) is
    # finite and the NaN-replacement branch never runs. This test is
    # expected to expose that discrepancy.
    result = masking_angle_passias(0.0, 0.5)
    assert np.isclose(result, 0.0, atol=1e-9)


def test_scalar_matches_array_elementwise():
    tilts = np.array([5.0, 20.0, 35.0, 50.0, 70.0])
    gcr = 0.4
    arr = masking_angle_passias(tilts, gcr)
    assert arr.shape == tilts.shape
    for t, a in zip(tilts, arr):
        assert np.isclose(masking_angle_passias(float(t), gcr), a)


def test_nan_tilt_stays_nan_and_others_unaffected():
    result = masking_angle_passias(np.array([np.nan, 30.0]), 0.5)
    assert np.isnan(result[0])
    assert np.isfinite(result[1])


def test_output_is_finite_for_valid_inputs():
    tilts = np.linspace(1.0, 89.0, 45)
    for gcr in (0.2, 0.4, 0.6, 0.8):
        result = masking_angle_passias(tilts, gcr)
        assert np.all(np.isfinite(result)), f"non-finite output at gcr={gcr}"


def test_masking_angle_nonnegative_for_valid_geometry():
    # A masking angle is a physical angle and should not be negative for
    # 0 <= tilt <= 90 with 0 < gcr < 1. Hand-evaluating the formula at
    # gcr=0.5 gives a negative value near tilt=60 degrees. This test is
    # expected to expose that issue; confirm the expected sign against the
    # Passias (1984) reference before relying on it.
    tilts = np.linspace(0.0, 90.0, 91)
    for gcr in (0.2, 0.4, 0.6):
        result = masking_angle_passias(tilts, gcr)
        assert np.all(result >= -1e-9), f"negative masking angle at gcr={gcr}"


def test_zero_gcr_does_not_raise_and_is_finite():
    # gcr=0 gives X=inf internally. The function must not raise, and it
    # must return finite values because non-finite results are replaced.
    result = masking_angle_passias(np.array([10.0, 45.0]), 0.0)
    assert np.all(np.isfinite(result))
