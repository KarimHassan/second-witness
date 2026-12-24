# generated: haiku / code-visible / passias-term4
# NOTE: In masking_angle_passias, term4 is computed as X * log(X) * cos(beta).
# The docstring equation, and the numerical integral it is validated against,
# use X * log(X) * sin(beta). The integration and vertical-panel tests below
# are expected to fail until that term is corrected.

import numpy as np
import pytest

from pvlib.shading import masking_angle_passias


def _reference_masking_angle(tilt_deg, gcr, n=400001):
    """Average of psi(z') over z' in [0, 1] by trapezoidal integration."""
    beta = np.radians(tilt_deg)
    x = 1.0 / gcr
    z = np.linspace(0.0, 1.0, n)
    denom = x + (z - 1.0) * np.cos(beta)
    # Domain requirement: the denominator must stay positive so that
    # arctan is single-valued. This holds when gcr < 1 / cos(beta).
    assert np.all(denom > 0)
    psi = np.arctan2((1.0 - z) * np.sin(beta), denom)
    h = 1.0 / (n - 1)
    integral = h * (psi.sum() - 0.5 * (psi[0] + psi[-1]))
    return np.degrees(integral)


def _vertical_reference(gcr):
    """Closed form for tilt = 90 deg, where sin = 1 and cos = 0."""
    x = 1.0 / gcr
    return np.degrees(np.arctan(1.0 / x) - 0.5 * x * np.log(x**2 + 1.0)
                      + x * np.log(x))


@pytest.mark.parametrize("tilt, gcr", [
    (10.0, 0.7),
    (20.0, 1.0),
    (30.0, 0.5),
    (45.0, 0.4),
    (60.0, 0.3),
    (75.0, 0.2),
    (89.0, 0.5),
])
def test_matches_numerical_integration(tilt, gcr):
    expected = _reference_masking_angle(tilt, gcr)
    result = masking_angle_passias(tilt, gcr)
    assert float(result) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("gcr", [0.25, 0.5, 1.0])
def test_vertical_panel_closed_form(gcr):
    expected = _vertical_reference(gcr)
    result = masking_angle_passias(90.0, gcr)
    assert float(result) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("gcr", [0.2, 0.5, 0.9])
def test_flat_panel_has_zero_masking(gcr):
    result = masking_angle_passias(0.0, gcr)
    assert float(result) == pytest.approx(0.0, abs=1e-9)


def test_nan_tilt_propagates():
    result = masking_angle_passias(np.nan, 0.5)
    assert np.isnan(float(result))


def test_array_matches_elementwise_reference():
    tilts = np.array([0.0, 15.0, 30.0, 60.0, 90.0])
    gcr = 0.5
    result = np.asarray(masking_angle_passias(tilts, gcr))
    expected = np.array([_reference_masking_angle(t, gcr) for t in tilts])
    assert result.shape == tilts.shape
    np.testing.assert_allclose(result, expected, atol=1e-5)


def test_masking_angle_within_zero_to_ninety_degrees():
    tilts = np.linspace(1.0, 89.0, 45)
    result = np.asarray(masking_angle_passias(tilts, 0.5))
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0.0)
    assert np.all(result < 90.0)


def test_masking_angle_increases_with_gcr():
    # Denser rows block more of the sky, so the average masking angle
    # should increase with ground coverage ratio at fixed tilt.
    gcrs = [0.2, 0.4, 0.6, 0.8]
    values = [float(masking_angle_passias(30.0, g)) for g in gcrs]
    assert all(b > a for a, b in zip(values, values[1:]))
