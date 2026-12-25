import numpy as np
import pytest

from backend.services.move_significance import notable_threshold

# The documentation gives no formula, multiplier, floor or fallback value,
# so no numeric threshold is asserted. Only the stated properties are tested:
# the result is a float giving a level for |day move| in percent.

SIGMAS = [None, 0.5, 1.0, 2.5, 10.0]


def _check_threshold(value):
    assert isinstance(value, float)
    assert np.isfinite(value)
    # it is compared with |day move|, which is >= 0, so expected lower bound = 0
    assert value >= 0.0


@pytest.mark.parametrize("sigma", SIGMAS)
def test_returns_usable_threshold_without_asset_class(sigma):
    _check_threshold(notable_threshold(sigma))


@pytest.mark.parametrize("sigma", SIGMAS)
def test_omitted_asset_class_matches_explicit_none(sigma):
    # documented default is None, so both calls have the same expected value
    assert notable_threshold(sigma) == notable_threshold(sigma, asset_class=None)


# NOT SETTLED: no rule links sigma to the threshold (sigma's unit and horizon, multiplier, floor or cap), so what value should a given sigma produce?
# NOT SETTLED: the roles of asset_class and a missing sigma are undefined, so which asset classes are recognised and what threshold applies to each, with and without sigma?
