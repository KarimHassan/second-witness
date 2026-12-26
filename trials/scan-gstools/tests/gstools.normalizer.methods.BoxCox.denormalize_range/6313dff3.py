import numpy as np
import pytest

from gstools.normalizer.methods import BoxCox


def check_range(result, lower, upper):
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert result[0] == pytest.approx(lower)
    assert result[1] == pytest.approx(upper)


def test_default_lmbda_gives_lower_bound_minus_one():
    # default lmbda = 1: y = x - 1 with x > 0, so (-1/1, inf) = (-1, inf)
    check_range(BoxCox().denormalize_range, -1.0, np.inf)


@pytest.mark.parametrize(
    "lmbda, lower",
    [
        (2.0, -0.5),  # -1/2 = -0.5
        (0.5, -2.0),  # -1/0.5 = -2
        (4.0, -0.25),  # -1/4 = -0.25
        (0.1, -10.0),  # -1/0.1 = -10
        (1, -1.0),  # -1/1 = -1, integer input
    ],
)
def test_positive_lmbda_is_bounded_below(lmbda, lower):
    # lmbda > 0: x^lmbda in (0, inf), so y in (-1/lmbda, inf)
    check_range(BoxCox(lmbda=lmbda).denormalize_range, lower, np.inf)


@pytest.mark.parametrize(
    "lmbda, upper",
    [
        (-2.0, 0.5),  # -1/(-2) = 0.5
        (-0.5, 2.0),  # -1/(-0.5) = 2
        (-4.0, 0.25),  # -1/(-4) = 0.25
        (-0.1, 10.0),  # -1/(-0.1) = 10
        (-1, 1.0),  # -1/(-1) = 1, integer input
    ],
)
def test_negative_lmbda_is_bounded_above(lmbda, upper):
    # lmbda < 0: x^lmbda in (0, inf), dividing by lmbda < 0 flips the
    # inequality, so y in (-inf, -1/lmbda)
    check_range(BoxCox(lmbda=lmbda).denormalize_range, -np.inf, upper)


def test_zero_lmbda_is_unbounded():
    # lmbda = 0: y = log(x) with x > 0 covers (-inf, inf)
    check_range(BoxCox(lmbda=0).denormalize_range, -np.inf, np.inf)


@pytest.mark.parametrize("lmbda", [-2.0, -0.5, 0.5, 2.0])
def test_transformed_values_lie_inside_range(lmbda):
    # y = (x^lmbda - 1) / lmbda for positive x must lie strictly inside
    x = np.array([0.1, 0.5, 1.0, 2.0, 10.0])
    y = (x**lmbda - 1.0) / lmbda
    lower, upper = BoxCox(lmbda=lmbda).denormalize_range
    assert np.all(y > lower)
    assert np.all(y < upper)


# LOOKS WRONG: the range is stated as only `(-1/lmbda, inf)` or `(-inf, -1/lmbda)`, I would expect `(-inf, inf)` to be listed for lmbda = 0 too, because y = log(x) is unbounded and -1/lmbda is undefined there.
