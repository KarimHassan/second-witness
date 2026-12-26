import numpy as np
import pytest
from scipy.special import hyp2f1

from gstools.covmodel.models import HyperSpherical

# cor(h) is the normalized correlation function, so h = s * r / len_scale.
# The documented formula then reads, with a = -(d - 1) / 2:
#   cor(h) = 1 - h * 2F1(1/2, a; 3/2; h^2) / 2F1(1/2, a; 3/2; 1)   for h < 1
#   cor(h) = 0                                                     for h >= 1

ATOL = 1e-10
H = np.array([0.0, 0.25, 0.5, 0.75])


@pytest.mark.parametrize(
    "dim, expected",
    [
        # d=1: 2F1(1/2, 0; 3/2; z) = 1, so cor = 1 - h
        (1, [1.0, 0.75, 0.5, 0.25]),
        # d=3: 2F1(1/2, -1; 3/2; z) = 1 - z/3, so cor = 1 - 1.5 h + 0.5 h^3
        # h=0.25: 1 - 0.375 + 0.0078125 = 0.6328125
        # h=0.5:  1 - 0.75  + 0.0625    = 0.3125
        # h=0.75: 1 - 1.125 + 0.2109375 = 0.0859375
        (3, [1.0, 0.6328125, 0.3125, 0.0859375]),
        # d=5: 2F1(1/2, -2; 3/2; z) = 1 - 2z/3 + z^2/5, value at 1 is 8/15
        # so cor = 1 - 15h/8 + 5h^3/4 - 3h^5/8
        # h=0.25: 1 - 0.46875 + 0.01953125 - 0.0003662109375 = 0.5504150390625
        # h=0.5:  1 - 0.9375  + 0.15625    - 0.01171875      = 0.20703125
        # h=0.75: 1 - 1.40625 + 0.52734375 - 0.0889892578125 = 0.0321044921875
        (5, [1.0, 0.5504150390625, 0.20703125, 0.0321044921875]),
    ],
)
def test_odd_dimensions_match_polynomials(dim, expected):
    model = HyperSpherical(dim=dim)
    np.testing.assert_allclose(model.cor(H), expected, rtol=0, atol=ATOL)


def test_2d_is_circular_model():
    # d=2: cor = 2/pi * (arccos(h) - h * sqrt(1 - h^2))
    # e.g. h=0.5: 2/pi * (1.0471976 - 0.4330127) = 0.3910022
    expected = 2 / np.pi * (np.arccos(H) - H * np.sqrt(1 - H**2))
    model = HyperSpherical(dim=2)
    np.testing.assert_allclose(model.cor(H), expected, rtol=0, atol=ATOL)


def test_4d_closed_form():
    # d=4: cor = 1 - I(h) / I(1), with I(h) = int_0^h (1 - t^2)^(3/2) dt
    # I(h) = h (1-h^2)^(3/2) / 4 + 3 h sqrt(1-h^2) / 8 + 3 arcsin(h) / 8
    # I(1) = 3 pi / 16
    # e.g. h=0.5: 1 - 0.4399192 / 0.5890486 = 0.25317
    integral = (
        H * (1 - H**2) ** 1.5 / 4
        + 3 * H * np.sqrt(1 - H**2) / 8
        + 3 * np.arcsin(H) / 8
    )
    expected = 1 - integral / (3 * np.pi / 16)
    model = HyperSpherical(dim=4)
    np.testing.assert_allclose(model.cor(H), expected, rtol=0, atol=ATOL)


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 5, 7, 10])
def test_matches_documented_hypergeometric_formula(dim):
    h = np.linspace(0.0, 0.99, 34)
    a = -(dim - 1) / 2
    # documented: 1 - h * 2F1(1/2, a; 3/2; h^2) / 2F1(1/2, a; 3/2; 1)
    expected = 1 - h * hyp2f1(0.5, a, 1.5, h**2) / hyp2f1(0.5, a, 1.5, 1.0)
    model = HyperSpherical(dim=dim)
    np.testing.assert_allclose(model.cor(h), expected, rtol=0, atol=ATOL)


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 5])
def test_unity_at_origin(dim):
    # h=0: 1 - 0 * (...) = 1
    assert np.isclose(HyperSpherical(dim=dim).cor(0.0), 1.0, rtol=0, atol=ATOL)


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 5])
def test_zero_at_and_beyond_range(dim):
    # h >= 1 (r >= len_scale / s): cor = 0
    h = np.array([1.0, 1.0001, 1.5, 2.0, 100.0])
    values = HyperSpherical(dim=dim).cor(h)
    np.testing.assert_allclose(values, np.zeros(5), rtol=0, atol=ATOL)


@pytest.mark.parametrize("dim", [1, 2, 3, 5])
def test_continuous_at_range(dim):
    # for h -> 1: 1 - 1 * F(1) / F(1) = 0
    value = HyperSpherical(dim=dim).cor(1.0 - 1e-9)
    assert np.isclose(value, 0.0, rtol=0, atol=1e-7)


def test_array_shape_preserved_with_mixed_ranges():
    h = np.array([[0.0, 0.5], [1.5, 0.25]])
    # d=3: cor = 1 - 1.5 h + 0.5 h^3 inside the range, 0 outside
    expected = np.array([[1.0, 0.3125], [0.0, 0.6328125]])
    values = HyperSpherical(dim=3).cor(h)
    assert np.shape(values) == (2, 2)
    np.testing.assert_allclose(values, expected, rtol=0, atol=ATOL)


def test_normalized_function_independent_of_len_scale_and_var():
    model = HyperSpherical(dim=3, len_scale=7.0, var=4.0, nugget=0.5)
    # normalized: h=0.5 gives 1 - 0.75 + 0.0625 = 0.3125
    assert np.isclose(model.cor(0.5), 0.3125, rtol=0, atol=ATOL)


# LOOKS WRONG: the model is derived from the "relative intersection area" of two d-dimensional hyperspheres, I would expect "relative intersection volume", since it is a length in 1D, an area only in 2D and a volume in 3D and above.
