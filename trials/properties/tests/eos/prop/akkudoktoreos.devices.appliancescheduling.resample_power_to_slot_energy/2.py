import numpy as np
import pytest

from akkudoktoreos.devices.appliancescheduling import resample_power_to_slot_energy


def check(power, input_s, slot_s, expected):
    result = resample_power_to_slot_energy(power, input_s, slot_s)
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(expected),)
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)


def test_equal_intervals_converts_power_to_energy():
    # Each value times 900 s / 3600 = 0.25 h
    # 1000*0.25 = 250, 2000*0.25 = 500, 500*0.25 = 125
    check([1000.0, 2000.0, 500.0], 900, 900, [250.0, 500.0, 125.0])


def test_ten_to_fifteen_minutes():
    # slot 0: (600 W*600 s + 1200 W*300 s) / 3600 = 200
    # slot 1: (1200 W*300 s + 1800 W*600 s) / 3600 = 400
    check([600.0, 1200.0, 1800.0], 600, 900, [200.0, 400.0])


def test_twenty_to_fifteen_minutes():
    # slot 0: 900*900/3600 = 225
    # slot 1: (900*300 + 1800*600)/3600 = 375
    # slot 2: 1800*600/3600 = 300
    check([900.0, 1800.0], 1200, 900, [225.0, 375.0, 300.0])


def test_several_inputs_combine_into_one_slot():
    # (100 + 200 + 300 + 400) W * 900 s / 3600 = 250
    check([100.0, 200.0, 300.0, 400.0], 900, 3600, [250.0])


def test_one_input_splits_over_several_slots():
    # 4 slots, each 1200*900/3600 = 300
    check([1200.0], 3600, 900, [300.0, 300.0, 300.0, 300.0])


def test_run_shorter_than_one_slot():
    # one occupied slot: 3600*600/3600 = 600
    check([3600.0], 600, 900, [600.0])


def test_partially_filled_last_slot():
    # 1500 s of run in 900 s slots gives 2 slots
    # slot 0: 1000*900/3600 = 250
    # slot 1: 1000*600/3600 = 500/3
    check([1000.0], 1500, 900, [250.0, 500.0 / 3.0])


def test_two_inputs_within_one_slot():
    # (3600*420 + 7200*420)/3600 = 1260
    check([3600.0, 7200.0], 420, 900, [1260.0])


def test_fractional_second_intervals():
    # run = 4.5 s, slots of 2.5 s give 2 slots
    # slot 0: (3600*1.5 + 7200*1.0)/3600 = 3.5
    # slot 1: (7200*0.5 + 10800*1.5)/3600 = 5.5
    check([3600.0, 7200.0, 10800.0], 1.5, 2.5, [3.5, 5.5])


def test_zero_power_inside_run():
    # slot 0: 1200*600/3600 = 200, plus 0 W for 300 s
    # slot 1: 0 W for 300 s, plus 2400*600/3600 = 400
    check([1200.0, 0.0, 2400.0], 600, 900, [200.0, 400.0])


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_accepts_sequence_types(container):
    # 1000*1800/3600 = 500, 3000*1800/3600 = 1500
    check(container([1000.0, 3000.0]), 1800, 1800, [500.0, 1500.0])


def test_integer_power_is_not_truncated():
    # 1*900/3600 = 0.25, 3*900/3600 = 0.75
    check(np.array([1, 3]), 900, 900, [0.25, 0.75])


def test_input_is_not_modified():
    power = np.array([600.0, 1200.0, 1800.0])
    original = power.copy()
    resample_power_to_slot_energy(power, 600, 900)
    np.testing.assert_array_equal(power, original)


@pytest.mark.parametrize(
    "input_s, slot_s",
    [(600, 900), (1200, 900), (900, 600), (60, 3600), (3600, 60), (7, 13), (13, 7)],
)
def test_matches_per_second_integration_and_conserves_energy(input_s, slot_s):
    rng = np.random.default_rng(1234)
    power = rng.uniform(0.0, 3000.0, size=11)

    # Power sampled for every second of the run
    per_second = np.repeat(power, input_s)
    # Number of occupied slots = ceil(run duration / slot duration)
    n_slots = (per_second.size + slot_s - 1) // slot_s
    # Slot energy [Wh] = sum of W * 1 s within the slot / 3600
    expected = [per_second[k * slot_s : (k + 1) * slot_s].sum() / 3600.0 for k in range(n_slots)]

    check(power, input_s, slot_s, expected)
    result = resample_power_to_slot_energy(power, input_s, slot_s)
    # Total energy = sum(power) * input duration / 3600
    assert result.sum() == pytest.approx(power.sum() * input_s / 3600.0)
