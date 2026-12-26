import numpy as np
import pytest

from gstools.mps.training_image import Variable


def _categorical_data():
    return np.indices((6, 6)).sum(axis=0) % 2.0


def _continuous_data():
    return np.arange(36, dtype=float).reshape(6, 6)


def _make(categorical=True, **kwargs):
    data = _categorical_data() if categorical else _continuous_data()
    return Variable("field", data, categorical=categorical, **kwargs)


@pytest.mark.parametrize("categorical", [True, False])
def test_distance_power_default_is_zero(categorical):
    var = _make(categorical=categorical)
    # signature default: distance_power=0.0
    assert var.distance_power == 0.0


@pytest.mark.parametrize("categorical", [True, False])
@pytest.mark.parametrize("delta", [0.0, 0.5, 1.0, 2.0, 3.75])
def test_distance_power_returns_constructor_value(categorical, delta):
    var = _make(categorical=categorical, distance_power=delta)
    # the exponent δ is the value supplied, with no transformation
    assert var.distance_power == delta


def test_distance_power_integer_input_keeps_value():
    var = _make(distance_power=2)
    # 2 == 2.0
    assert var.distance_power == 2.0


def test_distance_power_is_independent_between_instances():
    first = _make(distance_power=1.0)
    second = _make(distance_power=2.5)
    # each instance holds its own supplied exponent
    assert first.distance_power == 1.0
    assert second.distance_power == 2.5


def test_distance_power_can_be_overridden_by_replace():
    var = _make(distance_power=1.0)
    new = var.replace(distance_power=2.0)
    # override: 2.0; the original keeps 1.0
    assert new.distance_power == 2.0
    assert var.distance_power == 1.0


def test_distance_power_can_be_reset_to_zero_by_replace():
    var = _make(distance_power=1.5)
    new = var.replace(distance_power=0.0)
    # explicit override 0.0 replaces 1.5
    assert new.distance_power == 0.0
    assert var.distance_power == 1.5


def test_distance_power_preserved_when_replacing_other_setting():
    var = _make(distance_power=1.5, n_neighbors=16)
    new = var.replace(n_neighbors=8)
    # only n_neighbors changes (16 -> 8); δ stays 1.5
    assert new.n_neighbors == 8
    assert new.distance_power == 1.5


def test_distance_power_does_not_alter_other_settings():
    var = _make(distance_power=2.0, n_neighbors=8, max_radius=3.0)
    # each setting is reported as supplied
    assert var.distance_power == 2.0
    assert var.n_neighbors == 8
    assert var.max_radius == 3.0

# NOT SETTLED: distance_power is called a spatial-decay exponent but no node-weight formula is given (e.g. weight proportional to r**-δ, and how it is normalized or combined with cond_weight): what exactly is the weight of a neighbour at distance r?
# NOT SETTLED: no allowed range for distance_power is stated: are negative exponents (more weight on farther nodes) valid or rejected?
