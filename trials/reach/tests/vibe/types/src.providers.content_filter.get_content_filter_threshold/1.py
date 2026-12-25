import numpy as np

from src.providers.content_filter import get_content_filter_threshold


def test_returns_float():
    # Signature: -> float
    assert isinstance(get_content_filter_threshold(), float)


def test_returns_finite_value():
    # A fraction of responses must be a finite number
    assert np.isfinite(get_content_filter_threshold())


def test_threshold_is_a_fraction():
    # A fraction of blocked responses = blocked / total, with 0 <= blocked <= total,
    # so the lower bound is 0 / total = 0.0 and the upper bound is total / total = 1.0
    assert 0.0 <= get_content_filter_threshold() <= 1.0


def test_repeated_calls_agree_when_configuration_is_unchanged():
    # Nothing changes the configuration between calls, so second value = first value
    first = get_content_filter_threshold()
    second = get_content_filter_threshold()
    assert first == second


# NOT SETTLED: the source of the configured value and its default are not stated, so the returned number is not checked; which setting, environment variable or file supplies it, and what applies when it is unset?
