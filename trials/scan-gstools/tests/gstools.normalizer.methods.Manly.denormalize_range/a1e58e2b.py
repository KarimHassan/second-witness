import numpy as np
import pytest

from gstools.normalizer.methods import Manly


def check_range(result, lower, upper):
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert result[0] == pytest.approx(lower)
    assert result[1] == pytest.approx(upper)


def test_default_lmbda_range():
    # default lmbda = 1: y = exp(x) - 1 > -1/1 = -1, unbounded above
    check_range(Manly().denormalize_range, -1.0, np.inf)


@pytest.mark.parametrize(
    "lmbda, lower",
    [
        (1.0, -1.0),  # -1/1 = -1
        (2.0, -0.5),  # -1/2 = -0.5
        (0.5, -2.0),  # -1/0.5 = -2
        (4.0, -0.25),  # -1/4 = -0.25
        (0.1, -10.0),  # -1/0.1 = -10
    ],
)
def test_positive_lmbda_range(lmbda, lower):
    # lmbda > 0: exp(lmbda*x) in (0, inf), so y in (-1/lmbda, inf)
    check_range(Manly(lmbda=lmbda).denormalize_range, lower, np.inf)


@pytest.mark.parametrize(
    "lmbda, upper",
    [
        (-1.0, 1.0),  # -1/(-1) = 1
        (-2.0, 0.5),  # -1/(-2) = 0.5
        (-0.5, 2.0),  # -1/(-0.5) = 2
        (-4.0, 0.25),  # -1/(-4) = 0.25
        (-0.1, 10.0),  # -1/(-0.1) = 10
    ],
)
def test_negative_lmbda_range(lmbda, upper):
    # lmbda < 0: dividing (-1, inf) by a negative gives y in (-inf, -1/lmbda)
    check_range(Manly(lmbda=lmbda).denormalize_range, -np.inf, upper)


def test_zero_lmbda_range_is_whole_real_line():
    # lmbda = 0: y = x, and x is any real number, so y in (-inf, inf)
    check_range(Manly(lmbda=0).denormalize_range, -np.inf, np.inf)


@pytest.mark.parametrize("lmbda", [-2.0, -0.5, 0.5, 2.0])
def test_transformed_values_lie_inside_range(lmbda):
    x = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    # documented transform: y = (exp(lmbda*x) - 1) / lmbda
    y = (np.exp(lmbda * x) - 1.0) / lmbda
    lower, upper = Manly(lmbda=lmbda).denormalize_range
    assert np.all(y > lower)
    assert np.all(y < upper)


@pytest.mark.parametrize(
    "lmbda, x, bound",
    [
        (2.0, -20.0, -0.5),  # (exp(-40) - 1)/2 -> -1/2
        (-2.0, 20.0, 0.5),  # (exp(-40) - 1)/(-2) -> 1/2
    ],
)
def test_finite_bound_is_limit_of_transform(lmbda, x, bound):
    y = (np.exp(lmbda * x) - 1.0) / lmbda
    result = Manly(lmbda=lmbda).denormalize_range
    finite = [value for value in result if np.isfinite(value)]
    assert len(finite) == 1
    assert finite[0] == pytest.approx(bound)
    assert finite[0] == pytest.approx(y)


# LOOKS WRONG: the class summary says "Manly (1971)", I would expect "Manly (1976)", because the cited reference "Exponential data transformations" is dated 1976.
# LOOKS WRONG: denormalize_range lists only "(-1/lmbda, inf) or (-inf, -1/lmbda)", I would expect a third case (-inf, inf) for lmbda = 0, because the transform is then y = x and -1/lmbda is undefined.
