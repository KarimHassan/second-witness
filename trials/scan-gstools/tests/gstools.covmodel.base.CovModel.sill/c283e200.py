import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class ExpModel(CovModel):
    """Minimal concrete model: exponential correlation."""

    def cor(self, h):
        return np.exp(-np.abs(h))


def test_sill_default_arguments():
    model = ExpModel()
    # defaults: var=1.0, nugget=0.0 -> 1.0 + 0.0 = 1.0
    assert model.sill == pytest.approx(1.0)


@pytest.mark.parametrize(
    "var, nugget, expected",
    [
        (2.0, 0.5, 2.5),  # 2.0 + 0.5 = 2.5
        (3.0, 0.0, 3.0),  # 3.0 + 0.0 = 3.0
        (0.25, 4.0, 4.25),  # 0.25 + 4.0 = 4.25
        (0.1, 0.2, 0.3),  # 0.1 + 0.2 = 0.3
        (1e6, 1.0, 1000001.0),  # 1000000 + 1 = 1000001
        (1e-6, 2e-6, 3e-6),  # 1e-6 + 2e-6 = 3e-6
    ],
)
def test_sill_is_variance_plus_nugget(var, nugget, expected):
    model = ExpModel(var=var, nugget=nugget)
    assert model.sill == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_sill_does_not_depend_on_dimension(dim):
    model = ExpModel(dim=dim, var=2.0, nugget=0.75)
    # 2.0 + 0.75 = 2.75
    assert model.sill == pytest.approx(2.75)


@pytest.mark.parametrize("len_scale", [0.01, 1.0, 250.0])
def test_sill_does_not_depend_on_len_scale(len_scale):
    model = ExpModel(var=1.5, nugget=0.25, len_scale=len_scale)
    # 1.5 + 0.25 = 1.75
    assert model.sill == pytest.approx(1.75)


def test_sill_does_not_depend_on_anisotropy_or_rotation():
    model = ExpModel(
        dim=3,
        var=4.0,
        nugget=1.0,
        len_scale=[10.0, 5.0, 2.0],
        angles=[0.1, 0.2, 0.3],
    )
    # 4.0 + 1.0 = 5.0
    assert model.sill == pytest.approx(5.0)


def test_sill_with_latlon():
    model = ExpModel(latlon=True, var=2.0, nugget=0.5)
    # 2.0 + 0.5 = 2.5
    assert model.sill == pytest.approx(2.5)


def test_sill_with_temporal():
    model = ExpModel(temporal=True, spatial_dim=2, var=2.0, nugget=0.5)
    # 2.0 + 0.5 = 2.5
    assert model.sill == pytest.approx(2.5)


def test_sill_follows_updated_variance_and_nugget():
    model = ExpModel(var=1.0, nugget=0.0)
    model.var = 5.0
    # 5.0 + 0.0 = 5.0
    assert model.sill == pytest.approx(5.0)
    model.nugget = 2.0
    # 5.0 + 2.0 = 7.0
    assert model.sill == pytest.approx(7.0)


def test_sill_is_long_range_limit_of_variogram():
    model = ExpModel(var=2.0, nugget=0.5, len_scale=1.0)
    # sill = 2.0 + 0.5 = 2.5; at r=1000 the exponential correlation vanishes
    assert model.sill == pytest.approx(2.5)
    assert model.vario_nugget(np.array([1000.0]))[0] == pytest.approx(2.5)
