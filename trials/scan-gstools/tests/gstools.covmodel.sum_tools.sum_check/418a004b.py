import pytest
import gstools as gs
from gstools.covmodel.sum_tools import sum_check

# The documentation states only that consistency is checked. These tests
# therefore require only that clearly consistent sum models are accepted.
# No return value or rejection behaviour is assumed.


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_accepts_two_models_of_same_dimension(dim):
    model = gs.Gaussian(dim=dim) + gs.Exponential(dim=dim)
    sum_check(model)  # same dimension and coordinate type: must not raise


def test_accepts_three_models_with_different_parameters():
    model = (
        gs.Gaussian(dim=2, var=1.0, len_scale=2.0)
        + gs.Exponential(dim=2, var=0.5, len_scale=5.0)
        + gs.Spherical(dim=2, var=2.0, len_scale=10.0)
    )
    sum_check(model)  # differing variances and length scales are ordinary sums


def test_accepts_two_models_of_same_family():
    model = gs.Gaussian(dim=2, len_scale=1.0) + gs.Gaussian(dim=2, len_scale=4.0)
    sum_check(model)  # nested structures of one family: must not raise


def test_accepts_models_that_all_use_latlon():
    model = gs.Gaussian(latlon=True) + gs.Exponential(latlon=True)
    sum_check(model)  # both components use geographic coordinates


def test_accepts_models_that_all_are_temporal():
    model = gs.Gaussian(temporal=True, spatial_dim=2) + gs.Exponential(
        temporal=True, spatial_dim=2
    )
    sum_check(model)  # both components are spatio-temporal with 2 spatial dims


def test_accepts_same_model_when_checked_twice():
    model = gs.Gaussian(dim=2) + gs.Exponential(dim=2)
    sum_check(model)
    sum_check(model)  # a consistent model stays consistent on a second check


# NOT SETTLED: "consistency" is not defined; which properties (e.g. dim, latlon, temporal, geo_scale, anisotropy) must agree between the contained models and the sum?
# NOT SETTLED: the result of the check is not described; does the function raise on inconsistency or return a value, and what does it return on success?
