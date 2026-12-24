# generated: haiku / doc-only / shading.masking_angle_passias
import numpy as np
import pytest

from pvlib.shading import masking_angle_passias


def _psi(z, tilt_deg, gcr):
    """Integrand psi(z') from the documented definition, in radians."""
    beta = np.radians(tilt_deg)
    X = 1.0 / gcr
    return np.arctan((1.0 - z) * np.sin(beta) / (X + (z - 1.0) * np.cos(beta)))


def _definition_average_deg(tilt_deg, gcr, n=200001):
    """Average of psi over z' in [0, 1] by composite Simpson's rule, in degrees.

    Denominator X + (z - 1) cos(beta) >= X - cos(beta) > 0 for gcr <= 0.5,
    so the integrand is smooth on the whole interval.
    """
    z = np.linspace(0.0, 1.0, n)
    f = _psi(z, tilt_deg, gcr)
    h = z[1] - z[0]
    total = (f[0] + f[-1]
             + 4.0 * f[1:-1:2].sum()
             + 2.0 * f[2:-1:2].sum())
    return np.degrees(h / 3.0 * total)


def test_zero_tilt_gives_zero():
    # beta = 0: sin(beta) = 0, so psi(z') = arctan(0) = 0 for every z'.
    # Average = integral of 0 over [0, 1] = 0.
    result = masking_angle_passias(0.0, 0.5)
    assert result == pytest.approx(0.0, abs=1e-9)


def test_vertical_panel_gcr_one_closed_form():
    # beta = 90: sin = 1, cos = 0, so psi(z') = arctan(GCR * (1 - z')).
    # With u = 1 - z', integral_0^1 arctan(g u) du = arctan(g) - ln(1 + g^2) / (2g).
    # g = 1: arctan(1) = 0.7853982; ln(2) / 2 = 0.3465736;
    # difference = 0.4388246 rad; times 180/pi = 25.14280 degrees.
    expected = np.degrees(np.arctan(1.0) - np.log(2.0) / (2.0 * 1.0))
    result = masking_angle_passias(90.0, 1.0)
    assert result == pytest.approx(expected, abs=1e-6)
    assert result == pytest.approx(25.14280, abs=1e-4)


def test_vertical_panel_gcr_half_closed_form():
    # beta = 90, g = 0.5: arctan(0.5) = 0.4636476;
    # ln(1.25) / (2 * 0.5) = 0.2231436 / 1 = 0.2231436;
    # difference = 0.2405040 rad; times 180/pi = 13.77987 degrees.
    expected = np.degrees(np.arctan(0.5) - np.log(1.25) / (2.0 * 0.5))
    result = masking_angle_passias(90.0, 0.5)
    assert result == pytest.approx(expected, abs=1e-6)
    assert result == pytest.approx(13.77987, abs=1e-4)


@pytest.mark.parametrize("tilt", [5.0, 15.0, 30.0, 45.0, 60.0, 75.0, 89.0])
@pytest.mark.parametrize("gcr", [0.1, 0.25, 0.4, 0.5])
def test_matches_numerical_integral_of_definition(tilt, gcr):
    # Reference: the defining integral psi-bar = int_0^1 psi(z') dz',
    # evaluated numerically with Simpson's rule on 200001 points.
    expected = _definition_average_deg(tilt, gcr)
    result = masking_angle_passias(tilt, gcr)
    assert result == pytest.approx(expected, abs=1e-6)


def test_small_gcr_vertical_limit():
    # beta = 90, g = 0.01: closed form arctan(g) - ln(1 + g^2) / (2g)
    # expands to g/2 - g^3/12 + ..., so the result is about g/2 = 0.005 rad.
    # Relative error of the approximation is about g^2 / 6, around 2e-5.
    g = 0.01
    expected = np.degrees(g / 2.0)
    result = masking_angle_passias(90.0, g)
    assert result == pytest.approx(expected, rel=1e-3)


def test_increases_with_gcr():
    # For fixed z', psi = arctan(numerator / (X - (1 - z') cos(beta))) with
    # numerator >= 0. Larger GCR means smaller X, a smaller denominator, and
    # a larger psi. So the average must increase strictly with GCR.
    gcrs = [0.1, 0.2, 0.3, 0.4, 0.5]
    results = [masking_angle_passias(30.0, g) for g in gcrs]
    assert all(b > a for a, b in zip(results, results[1:]))


def test_array_input_matches_scalar_calls():
    tilts = np.array([10.0, 45.0, 80.0])
    gcr = 0.3
    result = np.asarray(masking_angle_passias(tilts, gcr))
    expected = np.array([masking_angle_passias(t, gcr) for t in tilts])
    assert result.shape == tilts.shape
    assert result == pytest.approx(expected, abs=1e-9)


def test_result_within_zero_and_ninety_degrees():
    # For beta in [0, 90], sin(beta) >= 0 and the denominator is positive,
    # so every psi(z') lies in [0, 90) degrees. The average does too.
    tilts = np.linspace(0.0, 90.0, 19)
    result = np.asarray(masking_angle_passias(tilts, 0.4))
    assert np.all(result >= -1e-9)
    assert np.all(result <= 90.0)
