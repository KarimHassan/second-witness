import math

import numpy as np
import pytest

from backend.services.move_significance import notable_threshold

# The documentation gives no formula, constants or asset-class names, so these
# tests check only what the signature and docstring state: the result is a float
# usable as a lower bound on |day move| in percent.

SIGMAS = [None, 0.5, 1.0, 2.0, 5.0]
ASSET_CLASSES = [None, "equity"]


@pytest.mark.parametrize("asset_class", ASSET_CLASSES)
@pytest.mark.parametrize("sigma", SIGMAS)
def test_returns_finite_float(sigma, asset_class):
    result = notable_threshold(sigma, asset_class)
    assert isinstance(result, float)
    assert math.isfinite(result)


@pytest.mark.parametrize("asset_class", ASSET_CLASSES)
@pytest.mark.parametrize("sigma", SIGMAS)
def test_threshold_is_not_negative(sigma, asset_class):
    # It bounds an absolute value, |day move| >= 0, so it cannot be below 0.
    assert notable_threshold(sigma, asset_class) >= 0.0


@pytest.mark.parametrize("sigma", SIGMAS)
def test_omitted_asset_class_equals_none(sigma):
    # The signature gives asset_class the default None.
    assert notable_threshold(sigma) == notable_threshold(sigma, None)


@pytest.mark.parametrize("asset_class", ASSET_CLASSES)
@pytest.mark.parametrize("sigma", SIGMAS)
def test_keyword_and_positional_calls_agree(sigma, asset_class):
    by_position = notable_threshold(sigma, asset_class)
    by_keyword = notable_threshold(sigma=sigma, asset_class=asset_class)
    assert np.isclose(by_position, by_keyword, rtol=0.0, atol=0.0)


# NOT SETTLED: no formula, multiplier, floor or fallback is given; how is the threshold computed from sigma and asset_class (including sigma=None), and which asset_class values are recognised?
# NOT SETTLED: the unit and horizon of sigma are unstated; is it a daily or annualised volatility, and is it in percent or as a fraction?
