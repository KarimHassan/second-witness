import numpy as np
import pytest

from backend.services.move_significance import notable_threshold

# The documentation gives no formula, multiplier, default or unit for sigma,
# so no numeric threshold value can be derived. These tests check only what is
# stated: the result is a float, it is a threshold on an absolute percentage
# move, and both inputs may be None.

SIGMAS = [None, 0.5, 1.0, 2.0, 5.0]
ASSET_CLASSES = [None, "equity", "crypto"]


@pytest.mark.parametrize("asset_class", ASSET_CLASSES)
@pytest.mark.parametrize("sigma", SIGMAS)
def test_returns_finite_float(sigma, asset_class):
    result = notable_threshold(sigma, asset_class)
    assert isinstance(result, float)
    assert np.isfinite(result)


@pytest.mark.parametrize("asset_class", ASSET_CLASSES)
@pytest.mark.parametrize("sigma", SIGMAS)
def test_threshold_is_not_negative_for_absolute_move(sigma, asset_class):
    # |day move| >= 0, so a meaningful cut-off on it is also >= 0
    assert notable_threshold(sigma, asset_class) >= 0.0


@pytest.mark.parametrize("sigma", SIGMAS)
def test_asset_class_defaults_to_none(sigma):
    # the signature states asset_class=None as the default
    assert notable_threshold(sigma) == notable_threshold(sigma, asset_class=None)


# NOT SETTLED: how the threshold is calculated from sigma and asset_class is not stated; which multiplier, floors or per-class values apply, and what is returned when sigma is None?
# NOT SETTLED: the unit and horizon of sigma are not stated; is it a daily or annualised volatility, and is it in percent or as a fraction?
