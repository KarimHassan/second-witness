import numpy as np
import pytest

from gstools.normalizer.methods import BoxCoxShift


def check_range(norm, lower, upper):
    result = norm.denormalize_range
    assert len(result) == 2
    assert result[0] == pytest.approx(lower)
    assert result[1] == pytest.approx(upper)


def test_default_parameters():
    # default lmbda = 1: lower = -1/1 = -1, upper = inf
    check_range(BoxCoxShift(), -1.0, np.inf)


@pytest.mark.parametrize(
    "lmbda, lower",
    [
        (0.5, -2.0),  # -1/0.5 = -2
        (1.0, -1.0),  # -1/1 = -1
        (2.0, -0.5),  # -1/2 = -0.5
        (4.0, -0.25),  # -1/4 = -0.25
    ],
)
def test_positive_lmbda(lmbda, lower):
    # x+s in (0, inf): y goes from -1/lmbda (x+s -> 0) to inf
    check_range(BoxCoxShift(lmbda=lmbda), lower, np.inf)


@pytest.mark.parametrize(
    "lmbda, upper",
    [
        (-0.5, 2.0),  # -1/(-0.5) = 2
        (-1.0, 1.0),  # -1/(-1) = 1
        (-2.0, 0.5),  # -1/(-2) = 0.5
        (-4.0, 0.25),  # -1/(-4) = 0.25
    ],
)
def test_negative_lmbda(lmbda, upper):
    # x+s in (0, inf): y goes from -inf (x+s -> 0) to -1/lmbda (x+s -> inf)
    check_range(BoxCoxShift(lmbda=lmbda), -np.inf, upper)


def test_zero_lmbda():
    # y = log(x+s) with x+s in (0, inf) covers (-inf, inf)
    check_range(BoxCoxShift(lmbda=0), -np.inf, np.inf)


@pytest.mark.parametrize("shift", [-3.0, 0.0, 0.5, 10.0])
@pytest.mark.parametrize(
    "lmbda, lower, upper",
    [
        (0.5, -2.0, np.inf),  # -1/0.5 = -2
        (0.0, -np.inf, np.inf),  # log covers all reals
        (-0.5, -np.inf, 2.0),  # -1/(-0.5) = 2
    ],
)
def test_range_independent_of_shift(shift, lmbda, lower, upper):
    # u = x+s runs over (0, inf) for any s, so s does not move the y limits
    check_range(BoxCoxShift(shift=shift, lmbda=lmbda), lower, upper)


@pytest.mark.parametrize("lmbda", [-2.0, -0.5, 0.0, 0.5, 2.0])
def test_transformed_values_lie_in_range(lmbda):
    u = np.array([1e-2, 0.5, 1.0, 2.0, 50.0])  # u = x + s > 0
    if lmbda == 0:
        y = np.log(u)
    else:
        y = (u**lmbda - 1) / lmbda
    lower, upper = BoxCoxShift(lmbda=lmbda, shift=1.5).denormalize_range
    assert np.all(y > lower)
    assert np.all(y < upper)


def test_range_after_documented_fit():
    norm = BoxCoxShift(shift=0.5)
    norm.fit(range(5), skip=["shift"])
    lower, upper = norm.denormalize_range
    # -1/0.6747515267420799 = about -1.4820 (lmbda from the documented example)
    assert lower == pytest.approx(-1 / 0.6747515267420799, rel=1e-4)
    assert upper == np.inf


# LOOKS WRONG: `denormalize_range` is documented as `(-1/lmbda, inf)` or `(-inf, -1/lmbda)` only, but I would expect `(-inf, inf)` to be listed for lmbda = 0, because the class's log transform covers all real numbers and -1/lmbda is undefined there.
