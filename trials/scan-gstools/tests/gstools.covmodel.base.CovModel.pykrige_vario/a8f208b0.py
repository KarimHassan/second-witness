import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class ExpModel(CovModel):
    """Exponential correlation: cor(h) = exp(-h)."""

    def cor(self, h):
        return np.exp(-np.asarray(h, dtype=float))


class GauModel(CovModel):
    """Gaussian correlation: cor(h) = exp(-h^2)."""

    def cor(self, h):
        return np.exp(-np.asarray(h, dtype=float) ** 2)


# Expected variogram for r > 0:
#   gamma(r) = nugget + var * (1 - cor(r / (len_scale / rescale)))


@pytest.mark.parametrize(
    "r, expected",
    [
        # h = 4/4 = 1: 0.5 + 2*(1 - 0.3678794412) = 1.7642411177
        (4.0, 1.7642411177),
        # h = 8/4 = 2: 0.5 + 2*(1 - 0.1353352832) = 2.2293294335
        (8.0, 2.2293294335),
    ],
)
def test_exponential_value_with_nugget(r, expected):
    model = ExpModel(dim=2, var=2.0, len_scale=4.0, nugget=0.5, rescale=1.0)
    assert model.pykrige_vario(r=r) == pytest.approx(expected, rel=1e-9)


def test_gaussian_value():
    model = GauModel(dim=2, var=3.0, len_scale=2.0, rescale=1.0)
    # h = 1/2: 3*(1 - exp(-0.25)) = 3*(1 - 0.7788007831) = 0.6635976508
    assert model.pykrige_vario(r=1.0) == pytest.approx(0.6635976508, rel=1e-9)


def test_array_distances():
    model = ExpModel(dim=2, var=2.0, len_scale=2.0, nugget=0.1, rescale=1.0)
    r = np.array([1.0, 2.0, 4.0])
    expected = [
        0.8869386806,  # 0.1 + 2*(1 - 0.6065306597)
        1.3642411177,  # 0.1 + 2*(1 - 0.3678794412)
        1.8293294335,  # 0.1 + 2*(1 - 0.1353352832)
    ]
    result = model.pykrige_vario(r=r)
    assert np.shape(result) == (3,)
    np.testing.assert_allclose(result, expected, rtol=1e-9)


def test_positional_call_with_none_args():
    model = ExpModel(dim=2, var=2.0, len_scale=4.0, nugget=0.5, rescale=1.0)
    # h = 1: 0.5 + 2*(1 - 0.3678794412) = 1.7642411177
    assert model.pykrige_vario(None, 4.0) == pytest.approx(
        1.7642411177, rel=1e-9
    )


def test_rescale_divides_length_scale():
    model = ExpModel(dim=2, var=1.0, len_scale=4.0, rescale=2.0)
    # rescaled length = 4/2 = 2, h = 4/2 = 2: 1 - 0.1353352832 = 0.8646647168
    assert model.pykrige_vario(r=4.0) == pytest.approx(0.8646647168, rel=1e-9)


def test_large_distance_reaches_sill():
    model = ExpModel(dim=2, var=2.0, len_scale=1.0, nugget=0.5, rescale=1.0)
    # sill = var + nugget = 2 + 0.5 = 2.5
    assert model.pykrige_vario(r=1e4) == pytest.approx(2.5, rel=1e-9)


def test_default_distance_without_nugget_is_zero():
    model = ExpModel(dim=2, var=2.0, len_scale=4.0, rescale=1.0)
    # r = 0, nugget = 0: 2*(1 - 1) = 0
    assert model.pykrige_vario() == pytest.approx(0.0, abs=1e-12)


def test_isotropic_ignores_anisotropy_and_rotation():
    model = ExpModel(
        dim=3,
        var=1.0,
        len_scale=[4.0, 2.0, 1.0],
        angles=[0.3, 0.2, 0.1],
        rescale=1.0,
    )
    # main len_scale = 4, h = 4/4 = 1: 1 - 0.3678794412 = 0.6321205588
    assert model.pykrige_vario(r=4.0) == pytest.approx(0.6321205588, rel=1e-9)


def test_reflects_updated_parameters():
    model = ExpModel(dim=2, var=1.0, len_scale=1.0, rescale=1.0)
    model.var = 5.0
    model.len_scale = 3.0
    model.nugget = 1.0
    # h = 3/3 = 1: 1 + 5*(1 - 0.3678794412) = 4.1606027940
    assert model.pykrige_vario(r=3.0) == pytest.approx(4.1606027940, rel=1e-9)


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget.", expected "Bounds for the anisotropy ratios.", since `nugget_bounds` already covers the nugget.

# NOT SETTLED: The `args` parameter of `pykrige_vario` is undocumented; should values passed there (as PyKrige passes variogram parameters) be ignored or override the model's parameters?
