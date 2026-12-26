import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exp(CovModel):
    """Exponential correlation of the normalized distance h."""

    def cor(self, h):
        return np.exp(-np.abs(h))


class Gau(CovModel):
    """Gaussian correlation of the normalized distance h."""

    def cor(self, h):
        return np.exp(-(np.asarray(h) ** 2))


def make_exp(**kwargs):
    params = dict(dim=3, var=2.0, len_scale=10.0, nugget=0.5, rescale=1.0)
    params.update(kwargs)
    return Exp(**params)


def test_zero_distance_gives_zero_despite_nugget():
    model = make_exp()
    # at r=0 a variogram respecting the nugget is 0, not the nugget 0.5
    assert np.asarray(model.vario_nugget(0.0)) == pytest.approx(0.0, abs=1e-12)


def test_positive_distances_include_nugget():
    model = make_exp()
    r = np.array([5.0, 10.0, 20.0])
    expected = [
        1.2869386805747332,  # 0.5 + 2*(1 - exp(-0.5))
        1.7642411176571153,  # 0.5 + 2*(1 - exp(-1))
        2.2293294335267746,  # 0.5 + 2*(1 - exp(-2))
    ]
    np.testing.assert_allclose(model.vario_nugget(r), expected, rtol=1e-10)


def test_scalar_positive_distance():
    model = make_exp()
    # 0.5 + 2*(1 - exp(-1)) = 1.7642411176571153
    assert np.asarray(model.vario_nugget(10.0)) == pytest.approx(
        1.7642411176571153, rel=1e-10
    )


def test_mixed_zero_and_positive_distances():
    model = make_exp()
    r = np.array([10.0, 0.0, 5.0, 0.0])
    expected = [
        1.7642411176571153,  # 0.5 + 2*(1 - exp(-1))
        0.0,  # r = 0
        1.2869386805747332,  # 0.5 + 2*(1 - exp(-0.5))
        0.0,  # r = 0
    ]
    np.testing.assert_allclose(
        model.vario_nugget(r), expected, rtol=1e-10, atol=1e-12
    )


def test_small_positive_distance_jumps_to_nugget():
    model = make_exp()
    # 0.5 + 2*(1 - exp(-0.001/10)) = 0.5 + 2*(1e-4 - 5e-9 + 1.667e-13)
    #   = 0.5001999900003333
    assert np.asarray(model.vario_nugget(1e-3)) == pytest.approx(
        0.5001999900003333, rel=1e-10
    )


def test_large_distance_reaches_sill():
    model = make_exp()
    # sill = var + nugget = 2 + 0.5 = 2.5
    assert np.asarray(model.vario_nugget(1e4)) == pytest.approx(2.5, rel=1e-10)


def test_zero_nugget():
    model = make_exp(nugget=0.0, len_scale=1.0)
    expected = [
        0.0,  # r = 0
        1.2642411176571153,  # 2*(1 - exp(-1))
    ]
    np.testing.assert_allclose(
        model.vario_nugget(np.array([0.0, 1.0])),
        expected,
        rtol=1e-10,
        atol=1e-12,
    )


def test_pure_nugget_without_variance():
    model = make_exp(var=0.0, nugget=0.7)
    expected = [
        0.0,  # r = 0
        0.7,  # 0.7 + 0*(1 - cor)
        0.7,  # 0.7 + 0*(1 - cor)
    ]
    np.testing.assert_allclose(
        model.vario_nugget(np.array([0.0, 1.0, 50.0])),
        expected,
        rtol=1e-10,
        atol=1e-12,
    )


def test_rescale_divides_length_scale():
    model = make_exp(rescale=2.0)
    # len_rescaled = 10 / 2 = 5
    expected = [
        0.0,  # r = 0
        1.7642411176571153,  # 0.5 + 2*(1 - exp(-5/5))
        2.2293294335267746,  # 0.5 + 2*(1 - exp(-10/5))
    ]
    np.testing.assert_allclose(
        model.vario_nugget(np.array([0.0, 5.0, 10.0])),
        expected,
        rtol=1e-10,
        atol=1e-12,
    )


def test_gaussian_model():
    model = Gau(dim=2, var=3.0, len_scale=2.0, nugget=1.0, rescale=1.0)
    expected = [
        0.0,  # r = 0
        2.896361676485673,  # 1 + 3*(1 - exp(-1))
        3.945053083333798,  # 1 + 3*(1 - exp(-4))
    ]
    np.testing.assert_allclose(
        model.vario_nugget(np.array([0.0, 2.0, 4.0])),
        expected,
        rtol=1e-10,
        atol=1e-12,
    )


def test_isotropic_ignores_anisotropy_and_rotation():
    model = make_exp(anis=[0.5, 0.25], angles=[0.3, 0.2, 0.1])
    expected = [
        0.0,  # r = 0
        1.7642411176571153,  # main len_scale: 0.5 + 2*(1 - exp(-1))
    ]
    np.testing.assert_allclose(
        model.vario_nugget(np.array([0.0, 10.0])),
        expected,
        rtol=1e-10,
        atol=1e-12,
    )


def test_integer_distances_are_not_truncated():
    model = make_exp()
    expected = [
        0.0,  # r = 0
        1.7642411176571153,  # 0.5 + 2*(1 - exp(-1))
        2.2293294335267746,  # 0.5 + 2*(1 - exp(-2))
    ]
    np.testing.assert_allclose(
        model.vario_nugget(np.array([0, 10, 20])),
        expected,
        rtol=1e-10,
        atol=1e-12,
    )


def test_shape_is_preserved_and_input_unchanged():
    model = make_exp()
    r = np.array([[0.0, 5.0], [10.0, 20.0]])
    original = r.copy()
    result = model.vario_nugget(r)
    expected = [
        [0.0, 1.2869386805747332],  # 0, 0.5 + 2*(1 - exp(-0.5))
        # 0.5 + 2*(1 - exp(-1)), 0.5 + 2*(1 - exp(-2))
        [1.7642411176571153, 2.2293294335267746],
    ]
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(r, original)


def test_follows_updated_nugget_and_variance():
    model = make_exp()
    model.var = 4.0
    model.nugget = 1.5
    expected = [
        0.0,  # r = 0
        4.028482235314231,  # 1.5 + 4*(1 - exp(-1))
    ]
    np.testing.assert_allclose(
        model.vario_nugget(np.array([0.0, 10.0])),
        expected,
        rtol=1e-10,
        atol=1e-12,
    )
