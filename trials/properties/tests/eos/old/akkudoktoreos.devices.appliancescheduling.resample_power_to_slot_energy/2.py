import numpy as np
import pytest

from akkudoktoreos.devices.appliancescheduling import resample_power_to_slot_energy


def check(result, expected):
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(expected),)
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)


def test_identical_intervals_convert_power_to_energy():
    result = resample_power_to_slot_energy([100.0, 200.0, 0.0, 400.0], 900, 900)
    # each slot: P * 900 s / 3600
    # 100/4 = 25, 200/4 = 50, 0, 400/4 = 100
    check(result, [25.0, 50.0, 0.0, 100.0])


def test_ten_to_fifteen_minutes():
    result = resample_power_to_slot_energy([600.0, 1200.0, 1800.0], 600, 900)
    expected = [
        200.0,  # (600*600 + 1200*300) / 3600
        400.0,  # (1200*300 + 1800*600) / 3600
    ]
    check(result, expected)


def test_twenty_to_fifteen_minutes_with_partial_last_slot():
    result = resample_power_to_slot_energy([900.0, 1800.0], 1200, 900)
    expected = [
        225.0,  # 900*900 / 3600
        375.0,  # (900*300 + 1800*600) / 3600
        300.0,  # 1800*600 / 3600, run ends at 2400 s
    ]
    check(result, expected)


def test_one_long_input_step_split_over_several_slots():
    result = resample_power_to_slot_energy([1000.0], 3600, 900)
    # 1000*900 / 3600 = 250 in each of 3600/900 = 4 slots
    check(result, [250.0, 250.0, 250.0, 250.0])


def test_several_input_steps_combined_into_one_slot():
    result = resample_power_to_slot_energy([100.0, 200.0, 300.0, 400.0], 900, 3600)
    # (100 + 200 + 300 + 400) * 900 / 3600 = 250
    check(result, [250.0])


def test_run_shorter_than_one_slot():
    result = resample_power_to_slot_energy([1200.0], 300, 900)
    # 1200*300 / 3600 = 100
    check(result, [100.0])


def test_run_just_longer_than_one_slot():
    result = resample_power_to_slot_energy([3600.0, 3600.0], 600, 900)
    expected = [
        900.0,  # 3600*900 / 3600
        300.0,  # 3600*(1200 - 900) / 3600
    ]
    check(result, expected)


def test_non_integer_second_intervals():
    result = resample_power_to_slot_energy([3600.0, 7200.0], 1.5, 2.5)
    expected = [
        3.5,  # (3600*1.5 + 7200*1.0) / 3600
        1.0,  # 7200*0.5 / 3600
    ]
    check(result, expected)


@pytest.mark.parametrize(
    "container",
    [list, tuple, np.array],
)
def test_accepts_different_sequence_types(container):
    result = resample_power_to_slot_energy(container([400.0, 800.0]), 900, 900)
    # 400*900/3600 = 100, 800*900/3600 = 200
    check(result, [100.0, 200.0])


def test_integer_power_values_are_not_truncated():
    result = resample_power_to_slot_energy([1, 2], 900, 900)
    # 1*900/3600 = 0.25, 2*900/3600 = 0.5
    check(result, [0.25, 0.5])


def test_input_array_is_not_modified():
    power = np.array([500.0, 1500.0, 700.0])
    original = power.copy()
    resample_power_to_slot_energy(power, 600, 900)
    np.testing.assert_array_equal(power, original)


@pytest.mark.parametrize(
    "input_interval, slot_interval, count",
    [
        (600, 900, 7),
        (1200, 900, 5),
        (420, 900, 11),
        (900, 420, 6),
        (60, 3600, 137),
        (3600, 60, 3),
        (7, 13, 29),
        (300, 900, 9),
    ],
)
def test_matches_one_second_integration(input_interval, slot_interval, count):
    power = np.random.default_rng(1234).uniform(1.0, 3000.0, size=count)
    # one sample per second; slot energy = sum(W * 1 s) / 3600
    per_second = np.repeat(power, input_interval)
    expected = [
        per_second[start : start + slot_interval].sum() / 3600.0
        for start in range(0, per_second.size, slot_interval)
    ]
    result = resample_power_to_slot_energy(power, input_interval, slot_interval)
    check(result, expected)
    # conservation: total Wh = sum(P) * input_interval / 3600
    assert result.sum() == pytest.approx(power.sum() * input_interval / 3600.0)
