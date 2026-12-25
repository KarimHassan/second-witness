"""Tests for the Coaxial.Rs property.

The documentation says only: surface resistivity, in ohm per square, returned
as a number or an array. It gives no formula, so no numerical value is checked
against one. The tests check the stated return type and what follows from the
quantity being the surface resistance of a conductor.
"""
import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.coaxial import Coaxial


def make_freq():
    # 5 points: 1, 2, 3, 4, 5 GHz
    return Frequency(1, 5, 5, unit="GHz")


def rs_on_band(line, freq):
    """Rs as an array on the frequency axis (a scalar is broadcast)."""
    return np.broadcast_to(np.asarray(line.Rs), freq.f.shape)


def test_rs_is_numeric_number_or_array():
    freq = make_freq()
    rs = np.asarray(Coaxial(freq).Rs)
    assert np.issubdtype(rs.dtype, np.number)
    # either a single number or one value per frequency point
    assert rs.shape in [(), freq.f.shape]


def test_rs_is_finite_real_and_positive():
    freq = make_freq()
    rs = rs_on_band(Coaxial(freq), freq)
    assert np.all(np.isfinite(rs))
    # a resistance has no imaginary part
    np.testing.assert_allclose(np.imag(rs), 0, atol=1e-15)
    # a conductor with finite conductivity has a positive surface resistance
    assert np.all(np.real(rs) > 0)


@pytest.mark.parametrize(
    "geometry",
    [
        {"Dint": 0.91e-3, "Dout": 2.95e-3},
        {"Dint": 3.04e-3, "Dout": 7.00e-3},
    ],
)
def test_rs_does_not_depend_on_diameters(geometry):
    # ohm per square is independent of the size of the conductor
    freq = make_freq()
    reference = rs_on_band(Coaxial(freq), freq)
    other = rs_on_band(Coaxial(freq, **geometry), freq)
    np.testing.assert_allclose(other, reference, rtol=1e-12)


def test_rs_does_not_depend_on_dielectric():
    # surface resistivity belongs to the conductor, not to the filling
    freq = make_freq()
    air = rs_on_band(Coaxial(freq), freq)
    filled = rs_on_band(Coaxial(freq, epsilon_r=2.3, tan_delta=2e-4), freq)
    np.testing.assert_allclose(filled, air, rtol=1e-12)


def test_rs_does_not_depend_on_port_impedance():
    # renormalizing the ports does not change the conductor
    freq = make_freq()
    raw = rs_on_band(Coaxial(freq), freq)
    renormalized = rs_on_band(Coaxial(freq, z0_port=50), freq)
    np.testing.assert_allclose(renormalized, raw, rtol=1e-12)


def test_rs_is_lower_for_a_better_conductor():
    freq = make_freq()
    copper = np.real(rs_on_band(Coaxial(freq, sigma=58e6), freq))
    poor = np.real(rs_on_band(Coaxial(freq, sigma=1e6), freq))
    assert np.all(copper < poor)


def test_rs_does_not_decrease_with_frequency():
    # skin effect can only confine the current further as frequency rises
    freq = make_freq()
    rs = np.real(rs_on_band(Coaxial(freq), freq))
    assert np.all(np.diff(rs) >= 0)


def test_rs_default_sigma_is_annealed_copper():
    # documented default: sigma = 58e6 S/m
    freq = make_freq()
    default = rs_on_band(Coaxial(freq), freq)
    explicit = rs_on_band(Coaxial(freq, sigma=58e6), freq)
    np.testing.assert_allclose(default, explicit, rtol=1e-12)


def test_rs_accepts_vector_sigma():
    # each element of a vector sigma must give the same result as the
    # corresponding scalar sigma at the same frequency
    freq = make_freq()
    sigma = np.array([58e6, 41.1e6, 14.5e6, 41.1e6, 58e6])
    vector = rs_on_band(Coaxial(freq, sigma=sigma), freq)
    expected = [rs_on_band(Coaxial(freq, sigma=s), freq)[i]
                for i, s in enumerate(sigma)]
    np.testing.assert_allclose(vector, expected, rtol=1e-12)


# LOOKS WRONG: Rs is given in "Ohm/area", I would expect "Ohm per square" (ohm), because surface resistivity is not divided by an area.

# NOT SETTLED: No formula is given for Rs (skin-depth limit, finite thickness `tout`, or dependence on `model`); which expression should it return?
# NOT SETTLED: With `inner_conductor` or `outer_conductor` given (coatings, roughness, mu_r), should Rs describe one of those conductors or only the bulk `sigma`?
