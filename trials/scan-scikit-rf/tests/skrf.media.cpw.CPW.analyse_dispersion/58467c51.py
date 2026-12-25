import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.cpw import CPW

# (zl_eff [ohm], ep_reff, ep_r, w [m], s [m], h [m])
CASES = [
    (50.0, 2.70, 4.5, 3.0e-3, 0.3e-3, 1.55e-3),
    (75.0, 5.20, 9.8, 0.2e-3, 0.2e-3, 0.635e-3),
    (110.0, 6.10, 11.9, 20e-6, 60e-6, 500e-6),
]


def make_cpw(ep_r, w, s, h):
    freq = Frequency(1, 10, 10, unit="GHz")
    return CPW(frequency=freq, w=w, s=s, h=h, ep_r=ep_r)


def run(case, f):
    zl_eff, ep_reff, ep_r, w, s, h = case
    cpw = make_cpw(ep_r, w, s, h)
    return cpw.analyse_dispersion(zl_eff, ep_reff, ep_r, w, s, h, f)


@pytest.mark.parametrize("case", CASES)
def test_returns_impedance_and_permittivity_arrays(case):
    f = np.array([1e9, 10e9, 100e9])
    result = run(case, f)
    assert len(result) == 2
    z, e = result
    assert isinstance(z, np.ndarray)
    assert isinstance(e, np.ndarray)
    # one value per frequency point: f has 3 points
    assert z.shape == (3,)
    assert e.shape == (3,)


@pytest.mark.parametrize("case", CASES)
def test_low_frequency_limit_is_quasi_static(case):
    # The quasi-static values are documented as the zero-frequency values,
    # so at 1 Hz: z = zl_eff and e = ep_reff (the inputs themselves).
    z, e = run(case, np.array([1.0]))
    np.testing.assert_allclose(z, case[0], rtol=1e-6)
    np.testing.assert_allclose(e, case[1], rtol=1e-6)


@pytest.mark.parametrize("case", CASES)
def test_values_are_finite_and_positive(case):
    f = np.logspace(6, 12, 25)
    z, e = run(case, f)
    assert np.all(np.isfinite(z))
    assert np.all(np.isfinite(e))
    assert np.all(np.real(z) > 0)
    assert np.all(np.real(e) > 0)


@pytest.mark.parametrize("case", CASES)
def test_each_frequency_point_is_evaluated_independently(case):
    # The value at a given frequency must not depend on the other points
    # in the sweep: element i of the sweep equals the single-point result.
    f = np.array([1e9, 30e9, 300e9])
    z, e = run(case, f)
    for i, fi in enumerate(f):
        zi, ei = run(case, np.array([fi]))
        np.testing.assert_allclose(z[i], zi[0], rtol=1e-12)
        np.testing.assert_allclose(e[i], ei[0], rtol=1e-12)


def test_array_inputs_from_quasi_static_tend_to_those_inputs():
    # Per-frequency quasi-static arrays: near 0 Hz each output element
    # equals the matching input element.
    zl_eff = np.array([50.0, 51.0, 52.0])
    ep_reff = np.array([2.70, 2.69, 2.68])
    ep_r = np.array([4.5, 4.48, 4.46])
    f = np.array([1.0, 2.0, 3.0])
    cpw = make_cpw(4.5, 3.0e-3, 0.3e-3, 1.55e-3)
    z, e = cpw.analyse_dispersion(
        zl_eff, ep_reff, ep_r, 3.0e-3, 0.3e-3, 1.55e-3, f
    )
    np.testing.assert_allclose(z, zl_eff, rtol=1e-6)
    np.testing.assert_allclose(e, ep_reff, rtol=1e-6)


# LOOKS WRONG: `rho` is documented in "ohm / m", I would expect "ohm * m", because resistivity (1.68e-8 for copper) is resistance times length.

# NOT SETTLED: No formula is given for z(f) and e(f) (nor how the Frankel and Gevorgian sources are combined), so which expressions, cutoff frequency and fitting constants should the method use away from zero frequency?
