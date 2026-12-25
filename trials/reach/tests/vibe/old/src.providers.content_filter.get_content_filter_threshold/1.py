import numpy as np

from src.providers.content_filter import get_content_filter_threshold


def test_returns_float():
    # The signature states a float return type.
    assert isinstance(get_content_filter_threshold(), float)


def test_returns_finite_value():
    # A configured fraction must be a real, finite number.
    assert np.isfinite(get_content_filter_threshold())


def test_returns_fraction_between_zero_and_one():
    # A fraction of blocked responses is blocked / total, with 0 <= blocked <= total,
    # so the bounds are 0 / total = 0.0 and total / total = 1.0.
    value = get_content_filter_threshold()
    assert 0.0 <= value <= 1.0


def test_repeated_calls_return_same_value():
    # With no configuration change between calls, the configured value is unchanged.
    first = get_content_filter_threshold()
    second = get_content_filter_threshold()
    assert first == second


# NOT SETTLED: the documentation does not say where the threshold is configured or what its default is, so which source and value should this function return when nothing has been overridden?
