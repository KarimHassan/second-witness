import numpy as np
import pytest

from gstools.covmodel.models import Integral


def test_bounds_returns_dict():
    bounds = Integral().default_opt_arg_bounds()
    assert isinstance(bounds, dict)


def test_bounds_only_contains_nu():
    bounds = Integral().default_opt_arg_bounds()
    assert set(bounds) == {"nu"}  # documented: {"nu": [0.0, 50.0, "oc"]}


def test_bounds_nu_lower_upper_and_type():
    lower, upper, kind = Integral().default_opt_arg_bounds()["nu"]
    assert lower == 0.0  # documented lower bound
    assert upper == 50.0  # documented upper bound
    assert kind == "oc"  # (0, 50]: lower open, upper closed


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_bounds_do_not_depend_on_dimension(dim):
    bounds = Integral(dim=dim).default_opt_arg_bounds()
    assert list(bounds["nu"]) == [0.0, 50.0, "oc"]  # same documented value


@pytest.mark.parametrize("nu", [0.5, 1.0, 10.0, 49.9])
def test_bounds_do_not_depend_on_current_nu(nu):
    bounds = Integral(nu=nu).default_opt_arg_bounds()
    assert list(bounds["nu"]) == [0.0, 50.0, "oc"]  # same documented value


def test_default_nu_lies_within_bounds():
    model = Integral()
    lower, upper, _ = model.default_opt_arg_bounds()["nu"]
    nu = model.default_opt_arg()["nu"]
    assert np.isclose(nu, 1.0)  # documented default
    assert lower < nu <= upper  # 0 < 1 <= 50


@pytest.mark.parametrize("nu", [0.1, 1.0, 25.0, 50.0])
def test_nu_inside_bounds_is_accepted(nu):
    model = Integral(nu=nu)
    # E_{1+nu/2}(0) = 1 / (nu/2) = 2/nu, so cor(0) = nu/2 * 2/nu = 1
    assert np.isclose(model.cor(0.0), 1.0)


@pytest.mark.parametrize("nu", [-1.0, 0.0, 50.001, 100.0])
def test_nu_outside_bounds_is_rejected(nu):
    # outside (0, 50]; the exception type is not documented
    with pytest.raises(Exception):
        Integral(nu=nu)
