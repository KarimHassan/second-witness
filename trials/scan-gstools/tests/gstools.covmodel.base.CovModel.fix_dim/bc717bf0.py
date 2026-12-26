import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class PlainModel(CovModel):
    """Minimal user model that does not ask for any fixed dimension."""

    def cor(self, h):
        return np.exp(-np.asarray(h, dtype=float) ** 2)


def test_fix_dim_base_model_keeps_default_dimension():
    model = PlainModel()
    model.fix_dim()
    # documented default: dim = 3
    assert model.dim == 3


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_fix_dim_base_model_keeps_requested_dimension(dim):
    model = PlainModel(dim=dim)
    model.fix_dim()
    # no fixed dimension was defined, so dim is the requested one
    assert model.dim == dim
    # not temporal: field_dim = dim
    assert model.field_dim == dim
    # not temporal: spatial_dim = dim
    assert model.spatial_dim == dim


def test_fix_dim_base_model_keeps_temporal_dimensions():
    model = PlainModel(temporal=True, spatial_dim=2)
    model.fix_dim()
    # spatial_dim = 2 as requested
    assert model.spatial_dim == 2
    # dim = spatial_dim + time = 2 + 1 = 3
    assert model.dim == 3
    # field_dim = spatial_dim + time = 2 + 1 = 3
    assert model.field_dim == 3


def test_fix_dim_base_model_keeps_latlon_dimension():
    model = PlainModel(latlon=True)
    model.fix_dim()
    # documented: latlon sets dim = 3
    assert model.dim == 3


# NOT SETTLED: "Set a fix dimension" does not say how the dimension is set (return value, with None for no fix, or changed state), so what should an override do, and what should the base method return?
# NOT SETTLED: Precedence is not stated, so should a fixed dimension override, or reject, a conflicting dim, spatial_dim, temporal or latlon setting?

# LOOKS WRONG: anis_bounds is documented as "Bounds for the nugget", expected "Bounds for the anisotropy ratios", since nugget_bounds already describes the nugget.
