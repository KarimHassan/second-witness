import numpy as np
import pytest

from akkudoktoreos.devices.appliancescheduling import resample_power_to_slot_energy


def check(power, dt_in, dt_slot, expected):
    result = resample_power_to_slot_energy(power, dt_in, dt_slot)
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(expected),)
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)


def test_equal_intervals_convert_power_to_energy():
    # 1000*900/3600 = 250; 2000*900/3600 = 500; 400*900/3600 = 100
    check([1000.0, 2000.0, 400.0], 900, 900, [250.0, 500.0, 100.0])


def test_downsampling_integer_ratio():
    # slot 0: (400+800)*900/3600 = 300; slot 1: (1200+1600)*900/3600 = 700
    check([400.0, 800.0, 1200.0, 1600.0], 900, 1800, [300.0, 700.0])


def test_upsampling_integer_ratio():
    # each quarter of 1200 W: 1200*900/3600 = 300; of 2400 W: 2400*900/3600 = 600
    check([1200.0, 2400.0], 3600, 900, [300.0] * 4 + [600.0] * 4)


def test_ten_to_fifteen_minutes():
    # slot 0: (600*600 + 1200*300)/3600 = 200
    # slot 1: (1200*300 + 1800*600)/3600 = 400
    check([600.0, 1200.0, 1800.0], 600, 900, [200.0, 400.0])


def test_twenty_to_fifteen_minutes():
    # slot 0: 900*900/3600 = 225
    # slot 1: (900*300 + 1800*600)/3600 = 375
    # slot 2: 1800*600/3600 + 3600*300/3600 = 300 + 300 = 600
    # slot 3: 3600*900/3600 = 900
    check([900.0, 1800.0, 3600.0], 1200, 900, [225.0, 375.0, 600.0, 900.0])


def test_partial_last_slot_holds_only_run_energy():
    # run lasts 600 s, one slot: 1200*600/3600 = 200
    check([1200.0], 600, 900, [200.0])


def test_partial_last_slot_after_full_slot():
    # slot 0: 3600*900/3600 = 900; slot 1: 3600*300/3600 = 300
    check([3600.0], 1200, 900, [900.0, 300.0])


def test_many_short_inputs_in_one_slot():
    # (100+200+300+400+500)*60/3600 = 25
    check([100.0, 200.0, 300.0, 400.0, 500.0], 60, 900, [25.0])


def test_non_integer_second_intervals():
    # slot 0 [0, 2.5): (3600*1.5 + 7200*1.0)/3600 = 3.5
    # slot 1 [2.5, 5): (7200*0.5 + 1440*1.5 [3.0-4.5])/3600 = 1.6, input ends at 4.5 s
    check([3600.0, 7200.0, 1440.0], 1.5, 2.5, [3.5, 1.6])


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_accepts_sequence_types(container):
    # slot 0: (100*600 + 200*300)/3600 = 33.333...; slot 1: 200*300/3600 = 16.666...
    check(container([100, 200]), 600, 900, [120000 / 3600, 60000 / 3600])


def test_integer_power_is_not_truncated():
    # 1*900/3600 = 0.25
    check([1, 1], 900, 900, [0.25, 0.25])


@pytest.mark.parametrize(
    "dt_in,dt_slot",
    [(600, 900), (1200, 900), (900, 3600), (3600, 900), (420, 900), (900, 420), (7, 13)],
)
def test_matches_one_second_integration_and_conserves_energy(dt_in, dt_slot):
    power = np.array([150.0, 2200.0, 75.0, 1800.0, 930.0, 10.0, 505.0])
    # reference: expand to 1 s samples, then sum W*s per slot and divide by 3600
    per_second = np.repeat(power, dt_in)
    expected = [
        per_second[start:start + dt_slot].sum() / 3600
        for start in range(0, per_second.size, dt_slot)
    ]
    check(power, dt_in, dt_slot, expected)
    result = resample_power_to_slot_energy(power, dt_in, dt_slot)
    # total energy = sum(P)*dt_in/3600
    assert result.sum() == pytest.approx(power.sum() * dt_in / 3600)
