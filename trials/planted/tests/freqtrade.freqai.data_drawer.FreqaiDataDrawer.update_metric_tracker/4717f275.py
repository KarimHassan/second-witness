import numpy as np
import pytest

from freqtrade.freqai.data_drawer import FreqaiDataDrawer


@pytest.fixture
def drawer(tmp_path):
    # An empty directory, so there is no previously saved state to load.
    config = {"freqai": {"enabled": True, "identifier": "metric-test"}}
    return FreqaiDataDrawer(tmp_path, config)


def _atoms(obj):
    """Yield every key and leaf value, without assuming how the tracker is nested."""
    if isinstance(obj, dict):
        for key, val in obj.items():
            yield from _atoms(key)
            yield from _atoms(val)
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            yield from _atoms(item)
    elif isinstance(obj, np.ndarray):
        for item in obj.ravel().tolist():
            yield from _atoms(item)
    elif hasattr(obj, "to_dict"):
        yield from _atoms(obj.to_dict())
    else:
        yield obj


def _has_number(obj, value):
    return any(
        isinstance(a, (int, float, np.number)) and a == pytest.approx(value)
        for a in _atoms(obj)
    )


def _has_name(obj, name):
    return any(isinstance(a, str) and name in a for a in _atoms(obj))


def test_update_returns_none(drawer):
    assert drawer.update_metric_tracker("train_time", 12.375, "BTC/USDT") is None


def test_update_adds_metric_value_and_names(drawer):
    drawer.update_metric_tracker("train_time", 12.375, "BTC/USDT")

    assert isinstance(drawer.metric_tracker, dict)
    assert _has_name(drawer.metric_tracker, "BTC/USDT")  # the pair passed in
    assert _has_name(drawer.metric_tracker, "train_time")  # the metric passed in
    assert _has_number(drawer.metric_tracker, 12.375)  # the value passed in


def test_custom_metric_name_is_accepted(drawer):
    drawer.update_metric_tracker("my_custom_metric", 0.625, "ETH/USDT")

    assert _has_name(drawer.metric_tracker, "my_custom_metric")
    assert _has_number(drawer.metric_tracker, 0.625)  # the value passed in


def test_second_update_records_new_value(drawer):
    drawer.update_metric_tracker("cpu_load", 0.25, "BTC/USDT")
    drawer.update_metric_tracker("cpu_load", 0.875, "BTC/USDT")

    # The latest value must be present whether history is kept or replaced.
    assert _has_number(drawer.metric_tracker, 0.875)


def test_adding_second_metric_keeps_first(drawer):
    drawer.update_metric_tracker("train_time", 12.375, "BTC/USDT")
    drawer.update_metric_tracker("inference_time", 3.625, "BTC/USDT")

    assert _has_name(drawer.metric_tracker, "train_time")
    assert _has_name(drawer.metric_tracker, "inference_time")
    assert _has_number(drawer.metric_tracker, 12.375)  # first value
    assert _has_number(drawer.metric_tracker, 3.625)  # second value


def test_same_metric_for_another_pair_keeps_first_pair(drawer):
    drawer.update_metric_tracker("train_time", 12.375, "BTC/USDT")
    drawer.update_metric_tracker("train_time", 7.125, "ETH/USDT")

    assert _has_name(drawer.metric_tracker, "BTC/USDT")
    assert _has_name(drawer.metric_tracker, "ETH/USDT")
    assert _has_number(drawer.metric_tracker, 12.375)  # BTC value
    assert _has_number(drawer.metric_tracker, 7.125)  # ETH value


# NOT SETTLED: "adding and updating" does not say whether a repeat call for the same pair and metric replaces the value or appends to a history; which should it do?
# NOT SETTLED: the stored layout (the `metric_tracker` attribute name is inferred, as are any nesting or timestamps) is not documented; what structure should readers of the tracker expect?
