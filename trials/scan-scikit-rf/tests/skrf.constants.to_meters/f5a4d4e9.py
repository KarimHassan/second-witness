import numpy as np
import pytest

from skrf.constants import to_meters


V_G = 2.0e8  # m/s, arbitrary group velocity, deliberately not the speed of light


def check(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    "value, unit, expected",
    [
        (3.5, "m", 3.5),          # 3.5 m * 1 = 3.5 m
        (250.0, "cm", 2.5),       # 250 * 1e-2 = 2.5 m
        (1500.0, "um", 1.5e-3),   # 1500 * 1e-6 = 1.5e-3 m
        (10.0, "in", 0.254),      # 10 * 0.0254 = 0.254 m
        (1000.0, "mil", 0.0254),  # 1000 mil = 1 in = 0.0254 m
        (1.0, "mil", 2.54e-5),    # 0.001 * 0.0254 = 2.54e-5 m
    ],
)
def test_length_units(value, unit, expected):
    check(to_meters(value, unit), expected)


@pytest.mark.parametrize(
    "value, unit, expected",
    [
        (2.0, "s", 4.0e8),      # 2 s * 2e8 m/s = 4e8 m
        (3.0, "us", 600.0),     # 3e-6 s * 2e8 m/s = 600 m
        (5.0, "ns", 1.0),       # 5e-9 s * 2e8 m/s = 1 m
        (40.0, "ps", 8.0e-3),   # 40e-12 s * 2e8 m/s = 8e-3 m
    ],
)
def test_time_units_use_group_velocity(value, unit, expected):
    check(to_meters(value, unit, v_g=V_G), expected)


def test_time_result_scales_with_group_velocity():
    check(to_meters(1.0, "ns", v_g=1.0e8), 0.1)  # 1e-9 s * 1e8 m/s = 0.1 m
    check(to_meters(1.0, "ns", v_g=3.0e8), 0.3)  # 1e-9 s * 3e8 m/s = 0.3 m


def test_default_unit_is_meters():
    check(to_meters(7.25), 7.25)  # default unit 'm': 7.25 * 1 = 7.25 m


def test_integer_input():
    check(to_meters(3, "cm"), 0.03)  # 3 * 1e-2 = 0.03 m


def test_negative_value_keeps_sign():
    check(to_meters(-4.0, "cm"), -0.04)  # -4 * 1e-2 = -0.04 m


def test_array_input_length_unit():
    d = np.array([1.0, 2.0, 10.0])
    # [1, 2, 10] * 0.0254 = [0.0254, 0.0508, 0.254] m
    check(to_meters(d, "in"), [0.0254, 0.0508, 0.254])


def test_array_input_time_unit():
    d = np.array([0.0, 1.0, 2.5])
    # [0, 1, 2.5] * 1e-9 s * 2e8 m/s = [0, 0.2, 0.5] m
    check(to_meters(d, "ns", v_g=V_G), [0.0, 0.2, 0.5])


def test_two_dimensional_array_keeps_shape():
    d = np.array([[100.0, 200.0], [300.0, 400.0]])
    # d * 1e-2 = [[1, 2], [3, 4]] m
    check(to_meters(d, "cm"), [[1.0, 2.0], [3.0, 4.0]])


def test_list_input():
    # [1, 2] * 1e-6 = [1e-6, 2e-6] m
    check(to_meters([1.0, 2.0], "um"), [1.0e-6, 2.0e-6])


def test_input_array_is_not_modified():
    d = np.array([1.0, 2.0])
    to_meters(d, "cm")
    np.testing.assert_array_equal(d, [1.0, 2.0])  # input stays [1, 2]


# LOOKS WRONG: the summary says "units of distance", but I would expect "units of distance or time", because s, us, ns and ps are time units that need v_g to become distances.
# LOOKS WRONG: the unit parameter is described as "the unit to that x is in", but I would expect "the unit that d is in", because the signature has no x.

# NOT SETTLED: a time unit with v_g left as None could raise or assume a velocity such as c; which should it do?
