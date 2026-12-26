import gstools as gs
import pytest
from gstools.field.tools import fmt_mean_norm_trend


def make_field(**kwargs):
    return gs.field.Field(gs.Gaussian(dim=2), **kwargs)


def test_returns_string_for_default_field():
    assert isinstance(fmt_mean_norm_trend(make_field()), str)


def test_returns_string_with_all_three_set():
    field = make_field(mean=7.0, normalizer=gs.normalizer.LogNormal, trend=3.0)
    assert isinstance(fmt_mean_norm_trend(field), str)


@pytest.mark.parametrize("mean", [7.0, -7.0])
def test_nondefault_mean_value_is_represented(mean):
    # the given mean is +/-7, so the digit 7 must appear in its representation
    result = fmt_mean_norm_trend(make_field(mean=mean))
    assert "7" in result


def test_different_means_give_different_strings():
    first = fmt_mean_norm_trend(make_field(mean=2.0))
    second = fmt_mean_norm_trend(make_field(mean=7.0))
    assert first != second


def test_constant_trend_value_is_represented():
    # the given trend is 3, so the digit 3 must appear in its representation
    result = fmt_mean_norm_trend(make_field(trend=3.0))
    assert "3" in result


def test_different_constant_trends_give_different_strings():
    first = fmt_mean_norm_trend(make_field(trend=3.0))
    second = fmt_mean_norm_trend(make_field(trend=8.0))
    assert first != second


def test_nondefault_normalizer_is_named():
    # the normalizer is LogNormal, so its representation must identify it
    result = fmt_mean_norm_trend(make_field(normalizer=gs.normalizer.LogNormal))
    assert "LogNormal" in result


def test_different_normalizers_give_different_strings():
    log_normal = make_field(normalizer=gs.normalizer.LogNormal)
    box_cox = make_field(normalizer=gs.normalizer.BoxCox)
    assert fmt_mean_norm_trend(log_normal) != fmt_mean_norm_trend(box_cox)


def test_callable_trend_is_distinguished_from_no_trend():
    def linear_trend(x, y):
        return x + y

    with_trend = fmt_mean_norm_trend(make_field(trend=linear_trend))
    without_trend = fmt_mean_norm_trend(make_field())
    assert isinstance(with_trend, str)
    assert with_trend != without_trend


def test_repeated_calls_give_same_string():
    field = make_field(mean=7.0, normalizer=gs.normalizer.LogNormal, trend=3.0)
    assert fmt_mean_norm_trend(field) == fmt_mean_norm_trend(field)


# NOT SETTLED: The exact string layout (labels, order, separators, leading comma, number precision, how callables and normalizer parameters appear) is not given; what exact string should be returned?
# NOT SETTLED: It is not said whether default values (no mean, identity normalizer, no trend) are printed or omitted; which should happen?
