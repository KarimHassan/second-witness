# ASSUMPTION, not taken from the documentation: the fields of HeatPumpProfile were not given.
# These tests assume `profile.performance_map` is a sequence of points, each with `.heat_w`.
# They use stand-in objects, so they do not check the real HeatPumpProfile class or its validation.
# An AttributeError here means the assumed layout is wrong, not that the maximum is wrong.
# Correct `make_profile` to match the real class before using the results as evidence.
from types import SimpleNamespace

import numpy as np
import pytest

from akkudoktoreos.optimization.request.thermal import max_heat_w


def make_profile(heats):
    return SimpleNamespace(performance_map=[SimpleNamespace(heat_w=h) for h in heats])


def test_single_point_is_the_size():
    # max(5000) = 5000
    assert max_heat_w(make_profile([5000.0])) == pytest.approx(5000.0)


def test_largest_heat_first():
    # max(9000, 7000, 4000) = 9000
    assert max_heat_w(make_profile([9000.0, 7000.0, 4000.0])) == pytest.approx(9000.0)


def test_largest_heat_in_middle():
    # max(3000, 8500, 6000) = 8500
    assert max_heat_w(make_profile([3000.0, 8500.0, 6000.0])) == pytest.approx(8500.0)


def test_largest_heat_last():
    # max(2000, 4000, 11000) = 11000
    assert max_heat_w(make_profile([2000.0, 4000.0, 11000.0])) == pytest.approx(11000.0)


def test_repeated_maximum_is_not_summed():
    # max(6000, 6000, 1000) = 6000, not 6000 + 6000 = 12000
    assert max_heat_w(make_profile([6000.0, 6000.0, 1000.0])) == pytest.approx(6000.0)


def test_fractional_watts_are_kept():
    # max(1234.5, 1234.25) = 1234.5
    assert max_heat_w(make_profile([1234.5, 1234.25])) == pytest.approx(1234.5)


def test_result_does_not_depend_on_point_order():
    # heats = 1000 * (1..10), so max = 1000 * 10 = 10000 in any order
    heats = 1000.0 * np.arange(1, 11)
    shuffled = np.random.default_rng(0).permutation(heats)
    assert max_heat_w(make_profile(shuffled.tolist())) == pytest.approx(10000.0)


# NOT SETTLED: the documentation does not say how HeatPumpProfile stores the performance map. Which fields and layout hold the heat values in watts?
