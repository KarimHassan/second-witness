# Scope: Correlogram.compute_covariances is abstract in this base class. The
# documentation says subclasses must implement it, so there is no computed value
# here to check. These tests cover only the abstract-method contract and the
# documented inputs an implementation reads. Passing them is NOT evidence that
# any concrete compute_covariances returns correct covariances.

import gstools as gs
import pytest

from gstools.cokriging.correlogram.base import Correlogram


def _model():
    return gs.Gaussian(dim=1, var=4.0, len_scale=2.0)


def test_compute_covariances_is_declared_abstract():
    # "Subclasses must implement compute_covariances"
    assert "compute_covariances" in Correlogram.__abstractmethods__


def test_base_class_cannot_be_instantiated():
    # "Abstract base class"
    with pytest.raises(TypeError):
        Correlogram(_model(), cross_corr=0.5, secondary_var=9.0)


def test_subclass_without_compute_covariances_cannot_be_instantiated():
    class MissingCompute(Correlogram):
        def cross_covariance(self, h):
            return h

    with pytest.raises(TypeError):
        MissingCompute(_model(), cross_corr=0.5, secondary_var=9.0)


def test_implementing_subclass_has_documented_inputs():
    class Complete(Correlogram):
        def compute_covariances(self):
            # Placeholder only; its return value is deliberately not tested.
            return None

        def cross_covariance(self, h):
            return None

    model = _model()
    corr = Complete(model, cross_corr=-0.5, secondary_var=9.0)

    assert corr.primary_model is model
    assert corr.cross_corr == -0.5  # passed in as -0.5
    assert corr.secondary_var == 9.0  # passed in as 9.0
    assert corr.primary_mean == 0.0  # documented default 0.0
    assert corr.secondary_mean == 0.0  # documented default 0.0


# NOT SETTLED: no formula is given for C_YZ0 (models "may use different formulas"), so should it be cross_corr * sqrt(C_Z0 * C_Y0) or something else for each model?
# NOT SETTLED: for a primary model with a nugget, should C_Z0 = C_Z(0) be primary_model.var or primary_model.sill (var + nugget)?
