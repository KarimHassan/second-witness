import numpy as np
import pytest

from gstools.covmodel.models import Rational


def test_returns_dict():
    bounds = Rational().default_opt_arg_bounds()
    assert isinstance(bounds, dict)


def test_only_alpha_has_bounds():
    bounds = Rational().default_opt_arg_bounds()
    # documented: {"alpha": [0.5, 50.0]}, so the only key is "alpha"
    assert set(bounds) == {"alpha"}


def test_alpha_bounds_values():
    bounds = Rational().default_opt_arg_bounds()
    # documented lower bound 0.5 and upper bound 50.0
    assert list(bounds["alpha"]) == [0.5, 50.0]


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_bounds_independent_of_dimension(dim):
    bounds = Rational(dim=dim).default_opt_arg_bounds()
    # the documented bounds do not depend on dim
    assert list(bounds["alpha"]) == [0.5, 50.0]


@pytest.mark.parametrize("alpha", [0.75, 1.0, 10.0, 49.0])
def test_bounds_independent_of_current_alpha(alpha):
    bounds = Rational(alpha=alpha).default_opt_arg_bounds()
    # the defaults stay [0.5, 50.0] for any alpha inside the range
    assert list(bounds["alpha"]) == [0.5, 50.0]


def test_bounds_independent_of_scale_and_variance():
    model = Rational(var=4.0, len_scale=100.0, nugget=0.5)
    bounds = model.default_opt_arg_bounds()
    # alpha is a dimensionless shape parameter: bounds remain [0.5, 50.0]
    assert list(bounds["alpha"]) == [0.5, 50.0]


def test_default_alpha_lies_within_bounds():
    model = Rational()
    lower, upper = model.default_opt_arg_bounds()["alpha"][:2]
    default = model.default_opt_arg()["alpha"]
    # documented default is 1.0, and 0.5 < 1.0 < 50.0
    assert default == pytest.approx(1.0)
    assert np.all((lower < default, default < upper))


# LOOKS WRONG: "alpha should be > 0.5" is stated, but the range and bounds are given as [0.5, 50], which reads as including 0.5; I would expect either ">= 0.5" or an interval open at the lower end, because the two statements disagree at 0.5.
# LOOKS WRONG: the correlation (1 + (s r/l)^2 / alpha)^(-alpha) with s=1 is attributed to Rasmussen, but I would expect (1 + r^2 / (2 alpha l^2))^(-alpha) from that source, so the length scales differ by a factor of sqrt(2).
# LOOKS WRONG: the model is said to converge to "the Gaussian model" exp(-(s r/l)^2) with s=1, but as I recall the GSTools Gaussian model uses s=sqrt(pi)/2 by default, so the limit would not match it at the same len_scale.
# LOOKS WRONG: alpha "should be > 0.5" is stated as a requirement, but I would expect alpha > 0, because the rational quadratic is a valid correlation function for every positive alpha.
