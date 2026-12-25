# The documentation does not give the configuration source or a default value,
# so these tests check only the return type, range and repeatability.
# They do not verify that the returned value matches what was configured.

from src.providers.content_filter import get_content_filter_threshold


def test_returns_float():
    # The signature states that the return type is float.
    assert isinstance(get_content_filter_threshold(), float)


def test_returns_a_fraction():
    value = get_content_filter_threshold()
    # A fraction of responses is a part over the whole:
    # minimum 0 / N = 0.0, maximum N / N = 1.0.
    assert 0.0 <= value <= 1.0


def test_repeated_calls_agree_when_configuration_is_unchanged():
    first = get_content_filter_threshold()
    second = get_content_filter_threshold()
    # Nothing is reconfigured between the calls, so second - first = 0.
    assert second == first


# NOT SETTLED: the source of the "configured" value is not stated; which setting, file or environment variable supplies it, and which takes precedence if there are several?
# NOT SETTLED: the value when nothing is configured is not stated; what default threshold should be returned?
