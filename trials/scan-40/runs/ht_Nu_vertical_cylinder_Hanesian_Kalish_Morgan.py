import warnings

import numpy as np
import pytest

from ht.conv_free_immersed import Nu_vertical_cylinder_Hanesian_Kalish_Morgan


def test_docstring_example():
    # Ra = 0.7 * 1e7 = 7e6; 0.48 * 7e6**0.23 = 18.01415...
    result = Nu_vertical_cylinder_Hanesian_Kalish_Morgan(0.7, 1e7)
    assert result == pytest.approx(18.014150492696604, rel=1e-10)


def test_lower_range_limit():
    # Ra = 1 * 1e6; 0.48 * 10**(6*0.23) = 0.48 * 10**1.38
    # = 0.48 * 23.9883291902 = 11.514398011
    result = Nu_vertical_cylinder_Hanesian_Kalish_Morgan(1.0, 1e6)
    assert result == pytest.approx(11.514398011, rel=1e-9)


def test_middle_of_range():
    # Ra = 1 * 1e7; 0.48 * 10**(7*0.23) = 0.48 * 10**1.61
    # = 0.48 * 40.7380277804 = 19.554253335
    result = Nu_vertical_cylinder_Hanesian_Kalish_Morgan(1.0, 1e7)
    assert result == pytest.approx(19.554253335, rel=1e-9)


def test_upper_range_limit():
    # Ra = 1 * 1e8; 0.48 * 10**(8*0.23) = 0.48 * 10**1.84
    # = 0.48 * 69.1830970919 = 33.207886604
    result = Nu_vertical_cylinder_Hanesian_Kalish_Morgan(1.0, 1e8)
    assert result == pytest.approx(33.207886604, rel=1e-9)


@pytest.mark.parametrize("Pr, Gr", [(0.5, 2e7), (2.0, 5e6), (10.0, 1e6), (0.8, 1.25e7)])
def test_depends_on_product_of_Pr_and_Gr(Pr, Gr):
    # Each pair gives Ra = Pr * Gr = 1e7, so Nu = 0.48 * 10**1.61 = 19.554253335
    result = Nu_vertical_cylinder_Hanesian_Kalish_Morgan(Pr, Gr)
    assert result == pytest.approx(19.554253335, rel=1e-9)


def test_power_law_exponent():
    # Nu(100*Ra) / Nu(Ra) = 100**0.23 = 10**0.46 = 2.88403150313
    low = Nu_vertical_cylinder_Hanesian_Kalish_Morgan(0.7, 1.5e6)
    high = Nu_vertical_cylinder_Hanesian_Kalish_Morgan(0.7, 1.5e8)
    assert high / low == pytest.approx(2.88403150313, rel=1e-9)


@pytest.mark.parametrize("Gr, expected", [
    # Ra = 1e4; 0.48 * 10**0.92 = 0.48 * 8.31763771103 = 3.99246610129
    (1e4, 3.99246610129),
    # Ra = 1e10; 0.48 * 10**2.3 = 0.48 * 199.526231497 = 95.7725911186
    (1e10, 95.7725911186),
])
def test_outside_range_evaluates_without_warning(Gr, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = Nu_vertical_cylinder_Hanesian_Kalish_Morgan(1.0, Gr)
    assert np.isclose(result, expected, rtol=1e-9, atol=0.0)

# NOT SETTLED: The equation uses Nu_H and Ra_H, but the Gr parameter does not state its characteristic length; should callers base Gr (and read Nu) on cylinder height H rather than diameter? I would expect height.
