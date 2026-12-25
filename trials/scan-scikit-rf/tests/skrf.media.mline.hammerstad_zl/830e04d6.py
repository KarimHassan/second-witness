import numpy as np
import pytest

from skrf.media.mline import hammerstad_zl

# The documentation names the quantity but gives no formula, so no numerical
# impedance values are asserted. The tests cover only what follows from the
# signature (NumberLike in and out) and from the result being the impedance
# of a quasi-static transmission line of width parameter u.

WIDTHS = [0.1, 0.5, 0.9, 2.0, 5.0, 10.0]


@pytest.mark.parametrize("u", WIDTHS)
def test_scalar_input_gives_finite_real_positive_scalar(u):
    z = hammerstad_zl(u)
    assert np.ndim(z) == 0
    assert np.isrealobj(z)
    assert np.isfinite(z)
    assert z > 0  # a passive, lossless line has a positive impedance


@pytest.mark.parametrize("shape", [(6,), (2, 3), (3, 1, 2)])
def test_array_input_preserves_shape(shape):
    u = np.array(WIDTHS).reshape(shape)
    z = np.asarray(hammerstad_zl(u))
    assert z.shape == shape
    assert np.isrealobj(z)
    assert np.all(np.isfinite(z))
    assert np.all(z > 0)


def test_array_result_matches_scalar_results():
    u = np.array(WIDTHS)
    expected = [hammerstad_zl(float(x)) for x in u]  # elementwise evaluation
    np.testing.assert_allclose(hammerstad_zl(u), expected, rtol=1e-12)


def test_result_is_independent_of_element_order():
    u = np.array(WIDTHS)
    # reversing the input must reverse the output
    np.testing.assert_allclose(hammerstad_zl(u[::-1]), hammerstad_zl(u)[::-1], rtol=1e-12)


def test_integer_input_matches_float_input():
    assert hammerstad_zl(2) == pytest.approx(hammerstad_zl(2.0), rel=1e-12)  # 2 == 2.0


def test_impedance_decreases_as_width_increases():
    # a wider strip has more capacitance and less inductance, so Z = sqrt(L/C) falls
    z = hammerstad_zl(np.linspace(0.1, 10.0, 100))
    assert np.all(np.diff(z) < 0)


def test_input_array_is_not_modified():
    u = np.array(WIDTHS)
    original = u.copy()
    hammerstad_zl(u)
    np.testing.assert_array_equal(u, original)  # evaluating a quantity leaves its argument alone


# NOT SETTLED: "Hammerstad quasi-static impedance" gives no formula or reference, so which one is meant (e.g. Hammerstad 1975 or Hammerstad-Jensen 1980)?
# NOT SETTLED: neither u nor the result is defined, so is u the ratio w/h, and is the return value in ohms for an air-filled line (ep_r = 1) or already corrected for the substrate permittivity?
