import math

import numpy as np
import pytest

from backend.services.move_significance import notable_threshold

# The documentation gives no formula, multiplier or fallback value, so these
# tests check only the stated properties of the result: it is a float giving a
# size of move (the threshold for |day move|), so it is finite and not negative.

SIGMAS = [None, 0.5, 1.0, 2.5, 10.0]
ASSET_CLASSES = [None, "equity", "crypto", "fx"]


def _assert_valid_threshold(value):
    assert isinstance(value, float)
    assert math.isfinite(value)
    # |day move| >= 0, so a threshold on it is expected to be >= 0
    assert value >= 0.0


@pytest.mark.parametrize("asset_class", ASSET_CLASSES)
@pytest.mark.parametrize("sigma", SIGMAS)
def test_returns_finite_non_negative_float(sigma, asset_class):
    _assert_valid_threshold(notable_threshold(sigma, asset_class))


@pytest.mark.parametrize("sigma", SIGMAS)
def test_asset_class_defaults_to_none(sigma):
    # Signature: asset_class=None, so omitting it equals passing None
    assert notable_threshold(sigma) == notable_threshold(sigma, None)


@pytest.mark.parametrize("asset_class", ASSET_CLASSES)
@pytest.mark.parametrize("sigma", SIGMAS)
def test_keyword_call_matches_positional_call(sigma, asset_class):
    by_keyword = notable_threshold(sigma=sigma, asset_class=asset_class)
    assert by_keyword == notable_threshold(sigma, asset_class)


def test_accepts_numpy_float_sigma():
    # np.float64 is a subclass of float; 1.5 is represented exactly
    result = notable_threshold(np.float64(1.5), "equity")
    _assert_valid_threshold(result)
    assert result == pytest.approx(notable_threshold(1.5, "equity"))

# NOT SETTLED: no rule maps sigma and asset_class to the threshold (multiplier, floor or cap, per-class values, fallback when sigma is None); what exact formula and constants should apply?
# NOT SETTLED: the unit and horizon of sigma are not stated; is it a daily or annualised volatility, and is it given in percent or as a fraction?
