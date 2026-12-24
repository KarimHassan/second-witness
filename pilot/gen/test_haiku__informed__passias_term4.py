# generated: haiku / informed / passias-term4
"""
Pytest checks for pvlib.shading.masking_angle_passias against the equation documented in its Notes.

Documented closed form (X = 1/GCR, beta = tilt):
    psi_avg = -(X/2) sin(beta) log|2 X cos(beta) - (X^2 + 1)|
              + (X cos(beta) - 1) arctan((X cos(beta) - 1) / (X sin(beta)))
              + (1 - X cos(beta)) arctan(cos(beta) / sin(beta))
              + X log(X) sin(beta)

Note: the implementation's fourth term uses cos(beta) where the documented equation uses sin(beta).
The tests below follow the documented equation, so they are expected to fail wherever X != 1 and beta is not 0.
"""
import numpy as np
import pytest

from pvlib.shading import masking_angle_passias


GRID_TILT = [10.0, 30.0, 45.0, 60.0, 75.0, 89.0]
GRID_GCR = [0.2, 0.4, 0.5, 0.8, 1.0]


def _documented_psi_avg_deg(tilt_deg, gcr):
    """Evaluate the documented closed-form equation, in degrees. Requires 0 < tilt < 90."""
    beta = np.radians(tilt_deg)
    s = np.sin(beta)
    c = np.cos(beta)
    X = 1.0 / gcr
    t1 = -X * s * np.log(np.abs(2 * X * c - (X**2 + 1))) / 2
    t2 = (X * c - 1) * np.arctan((X * c - 1) / (X * s))
    t3 = (1 - X * c) * np.arctan(c / s)
    t4 = X * np.log(X) * s
    return np.degrees(t1 + t2 + t3 + t4)


def _numeric_psi_avg_deg(tilt_deg, gcr, n=400001):
    """
    Midpoint-rule integral of psi(z') = arctan((1 - z) sin(beta) / (X + (z - 1) cos(beta)))
    over z' in [0, 1], in degrees. Valid when X > cos(beta), i.e. gcr * cos(beta) < 1.
    """
    beta = np.radians(tilt_deg)
    X = 1.0 / gcr
    z = (np.arange(n) + 0.5) / n
    psi = np.arctan((1 - z) * np.sin(beta) / (X + (z - 1) * np.cos(beta)))
    return np.degrees(np.mean(psi))


def test_vertical_panel_unit_gcr_closed_form():
    # beta = 90, X = 1: sin = 1, cos = 0.
    # term1 = -(1/2) ln|0 - 2| = -(1/2) ln 2
    # term2 = (0 - 1) arctan(-1/1) = arctan(1) = pi/4
    # term3 = (1 - 0) arctan(0/1) = 0
    # term4 = 1 * ln(1) * 1 = 0
    # sum = pi/4 - ln(2)/2 = 0.7853982 - 0.3465736 = 0.4388246 rad = 25.14278 deg
    expected = np.degrees(np.pi / 4 - np.log(2) / 2)
    assert float(masking_angle_passias(90.0, 1.0)) == pytest.approx(expected, abs=1e-9)


def test_vertical_panel_half_gcr_closed_form():
    # beta = 90, X = 2: sin = 1, cos = 0.
    # term1 = -(2/2) * 1 * ln|0 - (4 + 1)| = -ln 5 = -1.6094379
    # term2 = (0 - 1) arctan(-1/2) = arctan(1/2) = 0.4636476
    # term3 = (1 - 0) arctan(0/1) = 0
    # term4 = 2 * ln(2) * 1 = 1.3862944
    # sum = 0.4636476 - 1.6094379 + 1.3862944 = 0.2405041 rad = 13.77987 deg
    expected = np.degrees(np.arctan(0.5) - np.log(5) + 2 * np.log(2))
    assert float(masking_angle_passias(90.0, 0.5)) == pytest.approx(expected, abs=1e-9)


def test_tilt_60_unit_gcr_closed_form():
    # beta = 60, X = 1: sin = sqrt(3)/2, cos = 1/2.
    # term1 = -(1/2)(sqrt(3)/2) ln|1 - 2| = 0
    # term2 = (1/2 - 1) arctan((-1/2)/(sqrt(3)/2)) = (-1/2)(-pi/6) = pi/12
    # term3 = (1 - 1/2) arctan((1/2)/(sqrt(3)/2)) = (1/2)(pi/6) = pi/12
    # term4 = 1 * ln(1) * sin = 0
    # sum = pi/6 rad = 30 deg
    assert float(masking_angle_passias(60.0, 1.0)) == pytest.approx(30.0, abs=1e-9)


def test_tilt_60_half_gcr_closed_form():
    # beta = 60, X = 2: sin = sqrt(3)/2, cos = 1/2, so X cos - 1 = 0 and terms 2 and 3 vanish.
    # term1 = -(2/2)(sqrt(3)/2) ln|2*2*(1/2) - 5| = -(sqrt(3)/2) ln 3
    # term4 = 2 ln(2) (sqrt(3)/2) = sqrt(3) ln 2
    # sum = sqrt(3) (ln 2 - ln(3)/2) = 1.7320508 * 0.1438410 = 0.2491395 rad = 14.27464 deg
    expected = np.degrees(np.sqrt(3) * (np.log(2) - 0.5 * np.log(3)))
    assert float(masking_angle_passias(60.0, 0.5)) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("gcr", [0.2, 0.5, 1.0, 2.0])
def test_zero_tilt_gives_zero(gcr):
    # beta = 0: sin = 0, cos = 1. Every psi(z') = arctan(0) = 0, so the average is 0.
    # Documented terms: term1 = 0, term2 + term3 = (X-1)(pi/2) + (1-X)(pi/2) = 0, term4 = X ln(X) * 0 = 0.
    assert float(masking_angle_passias(0.0, gcr)) == pytest.approx(0.0, abs=1e-9)


def test_nan_tilt_propagates():
    assert np.isnan(float(masking_angle_passias(np.nan, 0.5)))


def test_array_input_matches_scalar_closed_forms():
    # 90 deg, gcr = 1 -> pi/4 - ln(2)/2 rad (see test_vertical_panel_unit_gcr_closed_form)
    # 60 deg, gcr = 1 -> pi/6 rad = 30 deg (see test_tilt_60_unit_gcr_closed_form)
    tilts = np.array([90.0, 60.0])
    expected = np.array([np.degrees(np.pi / 4 - np.log(2) / 2), 30.0])
    out = masking_angle_passias(tilts, 1.0)
    np.testing.assert_allclose(out, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("gcr", GRID_GCR)
def test_matches_documented_equation(gcr):
    for tilt in GRID_TILT:
        got = float(masking_angle_passias(tilt, gcr))
        want = float(_documented_psi_avg_deg(tilt, gcr))
        assert got == pytest.approx(want, rel=1e-9, abs=1e-9), (tilt, gcr)


@pytest.mark.parametrize(
    "tilt, gcr",
    [(10.0, 0.2), (30.0, 0.4), (45.0, 0.5), (60.0, 0.5),
     (60.0, 1.0), (75.0, 0.8), (89.0, 0.2)],
)
def test_matches_numerical_integration(tilt, gcr):
    # Independent check: integrate psi(z') from the Notes' non-dimensional Eqn 8 numerically.
    want = _numeric_psi_avg_deg(tilt, gcr)
    got = float(masking_angle_passias(tilt, gcr))
    assert got == pytest.approx(want, abs=1e-6), (tilt, gcr)


@pytest.mark.parametrize("gcr", GRID_GCR)
def test_result_within_physical_range(gcr):
    # psi(z') is arctan of a positive ratio, so it lies in (0, 90) deg; its average must too.
    for tilt in GRID_TILT:
        out = float(masking_angle_passias(tilt, gcr))
        assert 0.0 <= out <= 90.0, (tilt, gcr, out)
