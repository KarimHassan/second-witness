import numpy as np
import pytest

from akkudoktoreos.devices.appliancescheduling import resample_power_to_slot_energy


def assert_energy(result, expected):
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(expected),)
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)


def test_equal_intervals():
    result = resample_power_to_slot_energy([1000.0, 2000.0, 500.0], 900, 900)
    # 1000*900/3600=250; 2000*900/3600=500; 500*900/3600=125
    assert_energy(result, [250.0, 500.0, 125.0])


def test_10_to_15_minutes():
    result = resample_power_to_slot_energy([600.0, 1200.0, 1800.0], 600, 900)
    # slot 0: (600*600 + 1200*300)/3600 = 200
    # slot 1: (1200*300 + 1800*600)/3600 = 400
    assert_energy(result, [200.0, 400.0])


def test_20_to_15_minutes():
    result = resample_power_to_slot_energy([900.0, 1800.0, 3600.0], 1200, 900)
    # slot 0: 900*900/3600 = 225
    # slot 1: (900*300 + 1800*600)/3600 = 375
    # slot 2: (1800*600 + 3600*300)/3600 = 600
    # slot 3: 3600*900/3600 = 900
    assert_energy(result, [225.0, 375.0, 600.0, 900.0])


def test_downsampling_several_inputs_per_slot():
    result = resample_power_to_slot_energy([100.0, 200.0, 300.0, 400.0], 900, 3600)
    # (100 + 200 + 300 + 400)*900/3600 = 250
    assert_energy(result, [250.0])


def test_upsampling_one_input_over_several_slots():
    result = resample_power_to_slot_energy([2000.0], 3600, 900)
    # each of 4 slots: 2000*900/3600 = 500
    assert_energy(result, [500.0, 500.0, 500.0, 500.0])


def test_partial_last_slot():
    result = resample_power_to_slot_energy([1200.0, 1200.0], 600, 900)
    # slot 0: 1200*900/3600 = 300
    # slot 1: 1200*300/3600 = 100
    assert_energy(result, [300.0, 100.0])


def test_run_shorter_than_one_slot():
    result = resample_power_to_slot_energy([3600.0], 60, 900)
    # 3600*60/3600 = 60
    assert_energy(result, [60.0])


def test_tiny_overhang_occupies_additional_slot():
    result = resample_power_to_slot_energy([3600.0], 901, 900)
    # slot 0: 3600*900/3600 = 900; slot 1: 3600*1/3600 = 1
    assert_energy(result, [900.0, 1.0])


def test_fractional_intervals():
    result = resample_power_to_slot_energy([7200.0, 3600.0, 1800.0], 0.5, 1.0)
    # slot 0: (7200*0.5 + 3600*0.5)/3600 = 1.5
    # slot 1: 1800*0.5/3600 = 0.25
    assert_energy(result, [1.5, 0.25])


def test_zero_power_gap_inside_run():
    result = resample_power_to_slot_energy([1000.0, 0.0, 0.0, 1000.0], 900, 900)
    # 1000*900/3600 = 250; idle steps give 0
    assert_energy(result, [250.0, 0.0, 0.0, 250.0])


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_sequence_types(container):
    result = resample_power_to_slot_energy(container([400, 800]), 1800, 3600)
    # (400*1800 + 800*1800)/3600 = 600
    assert_energy(result, [600.0])


def test_integer_input_is_not_truncated():
    result = resample_power_to_slot_energy([1, 2], 900, 900)
    # 1*900/3600 = 0.25; 2*900/3600 = 0.5
    assert_energy(result, [0.25, 0.5])


def test_input_not_modified():
    power = np.array([100.0, 200.0, 300.0])
    original = power.copy()
    resample_power_to_slot_energy(power, 600, 900)
    np.testing.assert_array_equal(power, original)


@pytest.mark.parametrize(
    "input_s, slot_s",
    [(600, 900), (1200, 900), (900, 600), (420, 900), (900, 420), (1, 900), (3600, 900), (700, 1100)],
)
def test_matches_second_by_second_integral(input_s, slot_s):
    power = [150.0, 2200.0, 0.0, 75.5, 1800.0, 320.0, 990.0]
    # expand to one value per second; slot energy = sum of W*1s in the slot / 3600
    per_second = np.repeat(power, input_s)
    expected = [
        per_second[start : start + slot_s].sum() / 3600.0
        for start in range(0, len(per_second), slot_s)
    ]
    result = resample_power_to_slot_energy(power, input_s, slot_s)
    assert_energy(result, expected)
    # conservation: total Wh = sum(P)*input_s/3600
    assert result.sum() == pytest.approx(sum(power) * input_s / 3600.0)
