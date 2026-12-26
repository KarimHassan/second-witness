import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exp(CovModel):
    def cor(self, h):
        return np.exp(-h)


class Gau(CovModel):
    def cor(self, h):
        return np.exp(-(h**2))


class Fixed(CovModel):
    """Correlation ignores len_scale, so no length scale can change it."""

    def correlation(self, r):
        return np.exp(-np.abs(r))


MODELS = [Exp, Gau]


@pytest.mark.parametrize("cls", MODELS)
def test_integral_scale_matches_isotropic_calculation(cls):
    model = cls(dim=3, len_scale=2.5)
    # the main integral scale is the one calculated for the isotropic model
    assert model.integral_scale == pytest.approx(
        model.calc_integral_scale(), rel=1e-6
    )


@pytest.mark.parametrize("cls", MODELS)
def test_integral_scale_is_proportional_to_len_scale(cls):
    short = cls(dim=2, len_scale=2.0)
    long = cls(dim=2, len_scale=6.0)
    # correlation depends on r / len_scale, so the ratio is 6 / 2 = 3
    assert long.integral_scale / short.integral_scale == pytest.approx(
        3.0, rel=1e-5
    )


@pytest.mark.parametrize("cls", MODELS)
def test_integral_scale_respects_rescale(cls):
    plain = cls(len_scale=4.0, rescale=1.0)
    rescaled = cls(len_scale=4.0, rescale=2.0)
    # len_scale is divided by rescale, so the ratio is 1 / 2 = 0.5
    assert rescaled.integral_scale / plain.integral_scale == pytest.approx(
        0.5, rel=1e-5
    )


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_integral_scale_given_at_init(cls, dim):
    model = cls(dim=dim, integral_scale=7.0)
    # the model must match the given value: 7
    assert model.integral_scale == pytest.approx(7.0, rel=1e-5)
    assert model.calc_integral_scale() == pytest.approx(7.0, rel=1e-5)


@pytest.mark.parametrize("cls", MODELS)
def test_integral_scale_overrides_len_scale(cls):
    first = cls(len_scale=0.1, integral_scale=3.0)
    second = cls(len_scale=100.0, integral_scale=3.0)
    # len_scale is ignored, so both give 3 and share the same len_scale
    assert first.integral_scale == pytest.approx(3.0, rel=1e-5)
    assert second.integral_scale == pytest.approx(3.0, rel=1e-5)
    assert first.len_scale == pytest.approx(second.len_scale, rel=1e-5)


@pytest.mark.parametrize("cls", MODELS)
def test_integral_scale_setter(cls):
    model = cls(dim=3, var=2.0, len_scale=1.0, nugget=0.5)
    model.integral_scale = 12.0
    # the value set is the value read back: 12
    assert model.integral_scale == pytest.approx(12.0, rel=1e-5)
    assert model.calc_integral_scale() == pytest.approx(12.0, rel=1e-5)
    # setting a length does not touch variance or nugget
    assert model.var == pytest.approx(2.0)
    assert model.nugget == pytest.approx(0.5)


@pytest.mark.parametrize("cls", MODELS)
def test_integral_scale_setter_recalculates_len_scale(cls):
    model = cls(len_scale=2.0)
    start = model.integral_scale
    model.integral_scale = 3.0 * start
    # linear relation: len_scale = 2 * 3 = 6
    assert model.len_scale == pytest.approx(6.0, rel=1e-5)


@pytest.mark.parametrize("cls", MODELS)
def test_integral_scale_is_main_direction(cls):
    iso = cls(dim=3, len_scale=4.0)
    aniso = cls(dim=3, len_scale=4.0, anis=[0.5, 0.25])
    # transversal ratios do not change the main direction
    assert aniso.integral_scale == pytest.approx(iso.integral_scale, rel=1e-5)


@pytest.mark.parametrize("cls", MODELS)
def test_integral_scale_vec_follows_anisotropy(cls):
    model = cls(dim=3, integral_scale=8.0, anis=[0.5, 0.25])
    # [8, 8 * 0.5, 8 * 0.25] = [8, 4, 2]
    np.testing.assert_allclose(
        model.integral_scale_vec, [8.0, 4.0, 2.0], rtol=1e-5
    )


@pytest.mark.parametrize("cls", MODELS)
def test_integral_scale_list_sets_each_direction(cls):
    model = cls(dim=3, integral_scale=[10.0, 5.0, 2.0])
    # main scale is the first entry: 10
    assert model.integral_scale == pytest.approx(10.0, rel=1e-5)
    # anis = [5 / 10, 2 / 10] = [0.5, 0.2]
    np.testing.assert_allclose(model.anis, [0.5, 0.2], rtol=1e-5)
    np.testing.assert_allclose(
        model.integral_scale_vec, [10.0, 5.0, 2.0], rtol=1e-5
    )


def test_integral_scale_latlon_with_geo_scale():
    model = Exp(latlon=True, geo_scale=6371.0, integral_scale=500.0)
    # given in the unit of geo_scale and must be matched: 500
    assert model.integral_scale == pytest.approx(500.0, rel=1e-5)


def test_integral_scale_not_setable_at_init():
    with pytest.raises(ValueError):
        Fixed(integral_scale=5.0)


def test_integral_scale_not_setable_by_setter():
    model = Fixed()
    with pytest.raises(ValueError):
        model.integral_scale = 5.0


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", since it duplicates the text of `nugget_bounds`.

# NOT SETTLED: No formula is given for the integral scale, so absolute values are untested; is it the integral of the correlation from 0 to infinity along the main axis, or something else?
