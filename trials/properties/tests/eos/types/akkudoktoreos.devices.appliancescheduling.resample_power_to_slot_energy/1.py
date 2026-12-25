import numpy as np
import pytest

from akkudoktoreos.devices.appliancescheduling import resample_power_to_slot_energy


def check(result, expected):
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(expected),)
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)


def test_equal_intervals_converts_power_to_energy():
    result = resample_power_to_slot_energy([1000.0, 2000.0, 500.0], 900, 900)
    # 1000*900/3600 = 250; 2000*900/3600 = 500; 500*900/3600 = 125
    check(result, [250.0, 500.0, 125.0])


def test_one_hour_at_one_kilowatt_is_one_kilowatt_hour():
    result = resample_power_to_slot_energy([1000.0], 3600, 3600)
    # 1000 W * 3600 s / 3600 = 1000 Wh
    check(result, [1000.0])


def test_ten_to_fifteen_minutes():
    result = resample_power_to_slot_energy([600.0, 1200.0, 900.0], 600, 900)
    check(
        result,
        [
            200.0,  # (600*600 + 1200*300)/3600
            250.0,  # (1200*300 + 900*600)/3600
        ],
    )


def test_twenty_to_fifteen_minutes():
    result = resample_power_to_slot_energy([900.0, 1800.0, 600.0], 1200, 900)
    check(
        result,
        [
            225.0,  # 900*900/3600
            375.0,  # (900*300 + 1800*600)/3600
            350.0,  # (1800*600 + 600*300)/3600
            150.0,  # 600*900/3600
        ],
    )


def test_fine_to_coarse_with_partial_last_slot():
    result = resample_power_to_slot_energy([300.0, 600.0, 900.0, 1200.0], 300, 900)
    check(
        result,
        [
            150.0,  # (300 + 600 + 900)*300/3600
            100.0,  # 1200*300/3600
        ],
    )


def test_coarse_to_fine_splits_energy_evenly():
    result = resample_power_to_slot_energy([2000.0], 3600, 900)
    # each slot: 2000*900/3600 = 500
    check(result, [500.0, 500.0, 500.0, 500.0])


def test_partial_last_slot_counts_only_run_duration():
    result = resample_power_to_slot_energy([1200.0, 1200.0], 600, 900)
    # slot 0: 1200*900/3600 = 300; slot 1: 1200*300/3600 = 100
    check(result, [300.0, 100.0])


def test_run_shorter_than_one_slot():
    result = resample_power_to_slot_energy([1800.0], 60, 900)
    # 1800*60/3600 = 30
    check(result, [30.0])


def test_coprime_intervals():
    result = resample_power_to_slot_energy([3600.0, 7200.0], 7, 5)
    check(
        result,
        [
            5.0,  # 3600*5/3600
            8.0,  # (3600*2 + 7200*3)/3600
            8.0,  # 7200*4/3600
        ],
    )


def test_fractional_second_intervals():
    result = resample_power_to_slot_energy([3600.0, 7200.0], 2.5, 1.5)
    check(
        result,
        [
            1.5,  # 3600*1.5/3600
            2.0,  # (3600*1.0 + 7200*0.5)/3600
            3.0,  # 7200*1.5/3600
            1.0,  # 7200*0.5/3600
        ],
    )


@pytest.mark.parametrize(
    "input_interval, slot_interval",
    [(600, 900), (1200, 900), (900, 3600), (3600, 900), (7, 11), (11, 7), (60, 900)],
)
def test_matches_per_second_integration(input_interval, slot_interval):
    rng = np.random.default_rng(1234)
    power = rng.uniform(1.0, 3000.0, size=13)
    per_second = np.repeat(power, input_interval)
    # ceiling division: number of slots touched by the run
    n_slots = -(-per_second.size // slot_interval)
    padded = np.pad(per_second, (0, n_slots * slot_interval - per_second.size))
    # each sample lasts 1 s, so Wh = sum(W)/3600
    expected = padded.reshape(n_slots, slot_interval).sum(axis=1) / 3600.0

    result = resample_power_to_slot_energy(power, input_interval, slot_interval)

    check(result, expected)
    # total energy = sum(P_i) * input_interval / 3600
    assert result.sum() == pytest.approx(power.sum() * input_interval / 3600.0)


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_accepts_different_sequence_types(container):
    result = resample_power_to_slot_energy(container([400.0, 800.0]), 900, 1800)
    # (400 + 800)*900/3600 = 300
    check(result, [300.0])


def test_integer_power_values_are_not_truncated():
    result = resample_power_to_slot_energy([1, 2], 900, 900)
    # 1*900/3600 = 0.25; 2*900/3600 = 0.5
    check(result, [0.25, 0.5])


def test_input_is_not_modified():
    power = np.array([600.0, 1200.0, 900.0])
    original = power.copy()
    resample_power_to_slot_energy(power, 600, 900)
    np.testing.assert_array_equal(power, original)
