import numpy as np
import pytest

from gstools.normalizer.methods import BoxCoxShift


def check_range(norm, lower):
    result = norm.normalize_range
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert result[0] == pytest.approx(lower)
    assert np.isposinf(result[1])


def test_default_shift_gives_positive_half_line():
    # default shift = 0 -> (-0, inf) = (0, inf)
    check_range(BoxCoxShift(), 0.0)


def test_positive_shift_moves_lower_bound_down():
    # shift = 0.5 -> (-0.5, inf)
    check_range(BoxCoxShift(shift=0.5), -0.5)


def test_negative_shift_moves_lower_bound_up():
    # shift = -2 -> (-(-2), inf) = (2, inf)
    check_range(BoxCoxShift(shift=-2.0), 2.0)


@pytest.mark.parametrize(
    "shift, lower",
    [
        (1, -1.0),  # -(1) = -1
        (1e-8, -1e-8),  # -(1e-8) = -1e-8
        (1e6, -1e6),  # -(1e6) = -1000000
        (-7.25, 7.25),  # -(-7.25) = 7.25
    ],
)
def test_lower_bound_is_negated_shift(shift, lower):
    check_range(BoxCoxShift(shift=shift), lower)


@pytest.mark.parametrize("lmbda", [-2.0, 0.0, 0.5, 1.0, 3.0])
def test_range_does_not_depend_on_lmbda(lmbda):
    # shift = 1.5 -> (-1.5, inf) for every lmbda
    check_range(BoxCoxShift(lmbda=lmbda, shift=1.5), -1.5)


def test_range_after_fit_with_skipped_shift():
    norm = BoxCoxShift(shift=0.5)
    norm.fit(range(5), skip=["shift"])
    # shift is skipped, so it stays 0.5 -> (-0.5, inf)
    check_range(norm, -0.5)


def test_range_is_specific_to_each_instance():
    first = BoxCoxShift(shift=3.0)
    second = BoxCoxShift(shift=-4.0)
    # -(3) = -3
    check_range(first, -3.0)
    # -(-4) = 4
    check_range(second, 4.0)
