import numpy as np

from src.providers.content_filter import get_content_filter_threshold


def test_returns_float():
    # The signature states a float return.
    assert isinstance(get_content_filter_threshold(), float)


def test_returns_finite_value():
    # A configured warning threshold on a fraction must be a real number.
    assert np.isfinite(get_content_filter_threshold())


def test_value_is_a_fraction():
    # A fraction of responses is blocked / total, with 0 <= blocked <= total,
    # so the bounds are 0/total = 0.0 and total/total = 1.0.
    value = get_content_filter_threshold()
    assert 0.0 <= value <= 1.0


def test_repeated_calls_agree():
    # With the configuration unchanged, the configured value is unchanged:
    # first - second = 0.
    first = get_content_filter_threshold()
    second = get_content_filter_threshold()
    assert first == second


# NOT SETTLED: the docstring names no configuration source or default value, so the exact return value is untested; where is the threshold configured, and what is it when unset?
