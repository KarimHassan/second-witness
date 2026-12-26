import numpy as np
import pytest

from gstools.covmodel.models import JBessel


@pytest.mark.parametrize(
    "dim, lower",
    [
        (1, -0.5),  # 1/2 - 1 = -0.5
        (2, 0.0),  # 2/2 - 1 = 0.0
        (3, 0.5),  # 3/2 - 1 = 0.5
        (4, 1.0),  # 4/2 - 1 = 1.0
        (5, 1.5),  # 5/2 - 1 = 1.5
    ],
)
def test_nu_bounds_follow_dimension(dim, lower):
    bounds = JBessel(dim=dim).default_opt_arg_bounds()
    assert isinstance(bounds, dict)
    assert set(bounds) == {"nu"}
    assert len(bounds["nu"]) == 2
    np.testing.assert_allclose(bounds["nu"][0], lower)
    np.testing.assert_allclose(bounds["nu"][1], 50.0)  # fixed upper bound


def test_default_dimension_is_three():
    bounds = JBessel().default_opt_arg_bounds()
    # default dim = 3, so the lower bound is 3/2 - 1 = 0.5
    np.testing.assert_allclose(bounds["nu"], [0.5, 50.0])


def test_temporal_dimension_counts_towards_dim():
    model = JBessel(spatial_dim=2, temporal=True)
    bounds = model.default_opt_arg_bounds()
    # dim = 2 spatial + 1 temporal = 3, so the lower bound is 3/2 - 1 = 0.5
    np.testing.assert_allclose(bounds["nu"], [0.5, 50.0])


@pytest.mark.parametrize("nu", [0.5, 2.0, 10.0, 49.0])
def test_bounds_do_not_depend_on_current_nu(nu):
    bounds = JBessel(dim=3, nu=nu).default_opt_arg_bounds()
    # lower = 3/2 - 1 = 0.5, upper = 50.0, whatever value nu has
    np.testing.assert_allclose(bounds["nu"], [0.5, 50.0])


def test_bounds_do_not_depend_on_scale_parameters():
    model = JBessel(dim=2, var=4.0, len_scale=7.0, nugget=0.3)
    bounds = model.default_opt_arg_bounds()
    # lower = 2/2 - 1 = 0.0, upper = 50.0
    np.testing.assert_allclose(bounds["nu"], [0.0, 50.0])


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 5])
def test_default_nu_lies_within_bounds(dim):
    model = JBessel(dim=dim)
    lower, upper = model.default_opt_arg_bounds()["nu"]
    # documented default is nu = dim/2, one above the lower bound dim/2 - 1
    np.testing.assert_allclose(model.nu, dim / 2)
    assert lower <= model.nu <= upper
