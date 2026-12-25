import math

import numpy as np
import pytest

from akkudoktoreos.devices.appliancescheduling import resample_power_to_slot_energy


def check(power_w, input_s, slot_s, expected):
    result = resample_power_to_slot_energy(power_w, input_s, slot_s)
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(expected),)
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)


def test_equal_intervals():
    # 1000 W * 900 s / 3600 = 250 Wh; 2000 W * 900 s / 3600 = 500 Wh
    check([1000.0, 2000.0], 900, 900, [250.0, 500.0])


def test_ten_to_fifteen_minutes():
    # slot 0: (600*600 + 1200*300) / 3600 = 200
    # slot 1: (1200*300 + 1800*600) / 3600 = 400
    check([600.0, 1200.0, 1800.0], 600, 900, [200.0, 400.0])


def test_twenty_to_fifteen_minutes():
    # slot 0: 900*900 / 3600 = 225
    # slot 1: (900*300 + 1800*600) / 3600 = 375
    # slot 2: (1800*600 + 2700*300) / 3600 = 525
    # slot 3: 2700*900 / 3600 = 675
    check([900.0, 1800.0, 2700.0], 1200, 900, [225.0, 375.0, 525.0, 675.0])


def test_partially_filled_last_slot():
    # run lasts 1200 s, so it occupies 2 slots of 900 s
    # slot 0: 1200*900 / 3600 = 300; slot 1: 1200*300 / 3600 = 100
    check([1200.0, 1200.0], 600, 900, [300.0, 100.0])


def test_run_shorter_than_one_slot():
    # 1200 W * 600 s / 3600 = 200 Wh
    check([1200.0], 600, 900, [200.0])


def test_downsampling_to_one_hour():
    # (100 + 200 + 300 + 400) * 900 / 3600 = 250
    check([100.0, 200.0, 300.0, 400.0], 900, 3600, [250.0])


def test_upsampling_from_one_hour():
    # each slot: 2000 * 900 / 3600 = 500
    check([2000.0], 3600, 900, [500.0, 500.0, 500.0, 500.0])


def test_non_commensurate_intervals():
    # run lasts 14 s, so it occupies 5 slots of 3 s
    # slot 0: 3600*3/3600 = 3
    # slot 1: 3600*3/3600 = 3
    # slot 2: (3600*1 + 7200*2)/3600 = 5
    # slot 3: 7200*3/3600 = 6
    # slot 4: 7200*2/3600 = 4
    check([3600.0, 7200.0], 7, 3, [3.0, 3.0, 5.0, 6.0, 4.0])


def test_fractional_second_intervals():
    # run lasts 1.5 s, slots of 1 s
    # slot 0: (7200*0.5 + 14400*0.5)/3600 = 3
    # slot 1: 21600*0.5/3600 = 3
    check([7200.0, 14400.0, 21600.0], 0.5, 1.0, [3.0, 3.0])


def test_zero_power_inside_run():
    # slot 0: 3600*600/3600 = 600
    # slot 1: 3600*(1800-1200)/3600 = 600; the middle 600 s are zero
    check([3600.0, 0.0, 3600.0], 600, 900, [600.0, 600.0])


def test_accepts_tuple_and_array():
    # 400 W * 1800 s / 3600 = 200 Wh
    check((400.0,), 1800, 1800, [200.0])
    check(np.array([400.0]), 1800, 1800, [200.0])


@pytest.mark.parametrize(
    "input_s, slot_s",
    [(600, 900), (1200, 900), (60, 900), (900, 60), (420, 900), (3600, 900), (900, 3600)],
)
@pytest.mark.parametrize("n", [1, 5, 17])
def test_energy_conserved_and_length(input_s, slot_s, n):
    power = np.random.default_rng(n).uniform(1.0, 3000.0, size=n)
    result = resample_power_to_slot_energy(power, input_s, slot_s)
    # number of slots needed to cover n * input_s seconds
    assert len(result) == math.ceil(n * input_s / slot_s)
    # total Wh = sum(P_i) * input_s / 3600
    assert result.sum() == pytest.approx(power.sum() * input_s / 3600, rel=1e-9)


@pytest.mark.parametrize("input_s, slot_s", [(600, 900), (1200, 900), (420, 900)])
def test_each_slot_matches_time_weighted_integral(input_s, slot_s):
    power = [500.0, 2200.0, 80.0, 1500.0, 950.0, 3000.0, 10.0]
    # expand to 1 s samples; each sample holds P * 1 s / 3600 Wh
    per_second = np.repeat(power, input_s) / 3600.0
    # slot energy = sum of the samples inside [k*slot_s, (k+1)*slot_s)
    expected = [per_second[i : i + slot_s].sum() for i in range(0, len(per_second), slot_s)]
    check(power, input_s, slot_s, expected)
