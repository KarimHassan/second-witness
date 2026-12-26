import numpy as np
import pytest

from gstools import Gaussian
from gstools.cokriging.correlogram.base import Correlogram

# Correlogram.cross_covariance is an interface that subclasses must implement.
# The documentation gives no formula for the base class, so these tests check
# only the abstract contract. They do not verify any cross-covariance values.


def _compute_covariances(self):
    """Placeholder used only to satisfy the other required method."""
    return None


def _cross_covariance(self, h):
    """Placeholder used only to satisfy the method under test."""
    return h


def _model():
    return Gaussian(dim=1, var=2.0, len_scale=3.0)


def test_base_class_cannot_be_instantiated():
    with pytest.raises(TypeError):
        Correlogram(_model(), 0.5, 1.5)


def test_subclass_without_cross_covariance_cannot_be_instantiated():
    subclass = type(
        "MissingCrossCovariance",
        (Correlogram,),
        {"compute_covariances": _compute_covariances},
    )
    with pytest.raises(TypeError):
        subclass(_model(), 0.5, 1.5)


def test_cross_covariance_is_declared_abstract():
    assert "cross_covariance" in Correlogram.__abstractmethods__


def test_subclass_implementing_required_methods_can_be_instantiated():
    subclass = type(
        "Complete",
        (Correlogram,),
        {
            "compute_covariances": _compute_covariances,
            "cross_covariance": _cross_covariance,
        },
    )
    model = _model()
    corr = subclass(model, 0.5, 1.5, primary_mean=2.0, secondary_mean=-1.0)

    assert isinstance(corr, Correlogram)
    assert corr.primary_model is model
    assert np.isclose(corr.cross_corr, 0.5)  # passed in as 0.5
    assert np.isclose(corr.secondary_var, 1.5)  # passed in as 1.5
    assert np.isclose(corr.primary_mean, 2.0)  # passed in as 2.0
    assert np.isclose(corr.secondary_mean, -1.0)  # passed in as -1.0


# NOT SETTLED: the base method gives no formula for C_YZ(h), so no value at any ordinary distance can be tested; which formula must each concrete model (e.g. MM1) satisfy?
