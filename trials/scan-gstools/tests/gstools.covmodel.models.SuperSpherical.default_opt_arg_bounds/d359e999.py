import numpy as np
import pytest

from gstools.covmodel.models import SuperSpherical


@pytest.mark.parametrize(
    "dim, lower",
    [
        (1, 0.0),  # (1 - 1) / 2 = 0
        (2, 0.5),  # (2 - 1) / 2 = 0.5
        (3, 1.0),  # (3 - 1) / 2 = 1
        (4, 1.5),  # (4 - 1) / 2 = 1.5
        (7, 3.0),  # (7 - 1) / 2 = 3
    ],
)
def test_nu_bounds_follow_dimension(dim, lower):
    bounds = SuperSpherical(dim=dim).default_opt_arg_bounds()
    # The first two entries are the lower and upper limit: [(dim-1)/2, 50.0]
    assert bounds["nu"][0] == pytest.approx(lower)
    assert bounds["nu"][1] == pytest.approx(50.0)


def test_returns_dict_with_only_nu():
    bounds = SuperSpherical().default_opt_arg_bounds()
    assert isinstance(bounds, dict)
    # nu is the only documented optional argument
    assert set(bounds) == {"nu"}


def test_default_dimension_bounds():
    bounds = SuperSpherical().default_opt_arg_bounds()
    # default dim = 3, so the lower limit is (3 - 1) / 2 = 1
    np.testing.assert_allclose(bounds["nu"][:2], [1.0, 50.0])


@pytest.mark.parametrize("nu", [1.0, 2.5, 20.0, 50.0])
def test_bounds_do_not_depend_on_chosen_nu(nu):
    bounds = SuperSpherical(dim=3, nu=nu).default_opt_arg_bounds()
    # dim = 3 gives [(3 - 1) / 2, 50] = [1, 50] for any valid nu
    np.testing.assert_allclose(bounds["nu"][:2], [1.0, 50.0])


def test_bounds_do_not_depend_on_other_parameters():
    model = SuperSpherical(dim=2, var=4.0, len_scale=10.0, nugget=0.5)
    bounds = model.default_opt_arg_bounds()
    # dim = 2 gives [(2 - 1) / 2, 50] = [0.5, 50]
    np.testing.assert_allclose(bounds["nu"][:2], [0.5, 50.0])


def test_temporal_dimension_is_counted():
    model = SuperSpherical(temporal=True, spatial_dim=3)
    bounds = model.default_opt_arg_bounds()
    # dim = 3 spatial + 1 temporal = 4, so the lower limit is (4 - 1) / 2 = 1.5
    np.testing.assert_allclose(bounds["nu"][:2], [1.5, 50.0])


@pytest.mark.parametrize(
    "dim, lower",
    [
        (1, 0.0),  # (1 - 1) / 2 = 0
        (2, 0.5),  # (2 - 1) / 2 = 0.5
        (3, 1.0),  # (3 - 1) / 2 = 1
    ],
)
def test_default_nu_equals_lower_bound(dim, lower):
    model = SuperSpherical(dim=dim)
    # documented default of nu is (dim-1)/2, the same as the lower limit
    assert model.nu == pytest.approx(lower)
    assert model.default_opt_arg_bounds()["nu"][0] == pytest.approx(lower)
