import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLCovModel


class ExpTPL(TPLCovModel):
    """Minimal concrete model with a known normalized correlation, exp(-h)."""

    def cor(self, h):
        return np.exp(-np.abs(np.asarray(h, dtype=float)))


R = np.array([0.0, 0.1, 0.5, 1.0, 2.0, 5.0])


def _require_no_lower_truncation(model):
    # A single length scale can only set the whole shape if there is
    # no lower truncation. The default value is not documented.
    if not np.isclose(model.len_low_rescaled, 0.0):
        pytest.skip("default model has a non-zero lower truncation")


def test_correlation_is_one_at_zero_lag():
    model = ExpTPL(dim=2, len_scale=3.0)
    # a correlation of a value with itself is 1
    assert np.isclose(model.correlation(0.0), 1.0)


def test_correlation_array_matches_scalar_evaluation():
    model = ExpTPL(dim=2, len_scale=2.0)
    result = np.asarray(model.correlation(R))
    # one output per input lag
    assert result.shape == R.shape
    # each element is the correlation at that lag alone
    expected = [float(model.correlation(float(r))) for r in R]
    np.testing.assert_allclose(result, expected)


def test_correlation_does_not_depend_on_variance_or_nugget():
    base = ExpTPL(dim=2, len_scale=2.0, var=1.0, nugget=0.0)
    other = ExpTPL(dim=2, len_scale=2.0, var=7.5, nugget=0.3)
    # correlation is normalized, so neither var nor nugget enters it
    np.testing.assert_allclose(other.correlation(R), base.correlation(R))


def test_correlation_lies_between_zero_and_one_and_decreases():
    model = ExpTPL(dim=2, len_scale=2.0)
    _require_no_lower_truncation(model)
    result = np.asarray(model.correlation(R))
    # exp(-h) is in (0, 1] and strictly decreasing in h >= 0
    assert np.all(result > 0.0)
    assert np.all(result <= 1.0 + 1e-12)
    assert np.all(np.diff(result) < 0.0)


def test_correlation_scales_with_length_scale():
    short = ExpTPL(dim=2, len_scale=2.0)
    long = ExpTPL(dim=2, len_scale=6.0)
    _require_no_lower_truncation(short)
    _require_no_lower_truncation(long)
    # 6.0 / 2.0 = 3, so lag 3*r in `long` equals lag r in `short`
    np.testing.assert_allclose(long.correlation(3.0 * R), short.correlation(R))


# NOT SETTLED: "TPL - correlation function" gives no formula combining cor, len_low_rescaled and len_up_rescaled, so no exact values are tested; what is correlation(r), including its power-law weights?
# NOT SETTLED: the default lower truncation is not stated; is it zero, and does correlation(r) then equal cor(r / len_up_rescaled)?
