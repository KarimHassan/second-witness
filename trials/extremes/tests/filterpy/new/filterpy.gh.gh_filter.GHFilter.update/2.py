import numpy as np
from numpy.testing import assert_allclose

from filterpy.gh.gh_filter import GHFilter


def check(got, expected):
    assert_allclose(got, expected, rtol=1e-9, atol=0)


def make_filter():
    return GHFilter(x=10.0, dx=4.0, dt=0.5, g=0.6, h=0.3)


def test_documented_scalar_example():
    f = GHFilter(x=0.0, dx=0.0, dt=1.0, g=0.8, h=0.2)

    x, dx = f.update(z=1)
    check(x, 0.8)   # 0 + 0.8 * 1
    check(dx, 0.2)  # 0 + 0.2 * 1 / 1

    x, dx = f.update(z=2, g=1, h=0.01)
    check(x, 2.0)    # prediction 0.8 + 0.2 * 1 = 1.0, then 1.0 + 1 * 1.0
    check(dx, 0.21)  # 0.2 + 0.01 * 1.0 / 1


def test_documented_array_example():
    f = GHFilter(x=np.array([0, 1]), dx=np.array([0, 0]), dt=1, g=0.8, h=0.02)

    x, dx = f.update(np.array([2, 4]))

    check(x, [1.6, 3.4])     # [0 + 0.8 * 2, 1 + 0.8 * 3]
    check(dx, [0.04, 0.06])  # [0.02 * 2, 0.02 * 3]


def test_non_unit_time_step_return_and_state():
    f = make_filter()

    x, dx = f.update(15.0)

    # prediction = 10 + 4 * 0.5 = 12; residual = 15 - 12 = 3
    check(x, 13.8)  # 12 + 0.6 * 3
    check(dx, 5.8)  # 4 + 0.3 * 3 / 0.5
    check(f.x, 13.8)
    check(f.dx, 5.8)


def test_predictions_and_measurement_are_stored():
    f = make_filter()

    f.update(15.0)

    check(f.x_prediction, 12.0)  # 10 + 4 * 0.5
    check(f.dx_prediction, 4.0)  # derivative before the measurement
    check(f.z, 15.0)


def test_negative_residual():
    f = make_filter()

    x, dx = f.update(7.0)

    # prediction 12; residual = 7 - 12 = -5
    check(x, 9.0)   # 12 + 0.6 * (-5)
    check(dx, 1.0)  # 4 + 0.3 * (-5) / 0.5


def test_second_call_with_new_measurement():
    f = make_filter()
    f.update(15.0)

    x, dx = f.update(20.0)

    # prediction = 13.8 + 5.8 * 0.5 = 16.7; residual = 3.3
    check(x, 18.68)  # 16.7 + 0.6 * 3.3
    check(dx, 7.78)  # 5.8 + 0.3 * 3.3 / 0.5
    check(f.x_prediction, 16.7)
    check(f.dx_prediction, 5.8)
    check(f.z, 20.0)


def test_override_g_only():
    f = make_filter()

    x, dx = f.update(15.0, g=1.0)

    check(x, 15.0)  # 12 + 1.0 * 3
    check(dx, 5.8)  # 4 + 0.3 * 3 / 0.5


def test_override_h_only():
    f = make_filter()

    x, dx = f.update(15.0, h=0.1)

    check(x, 13.8)  # 12 + 0.6 * 3
    check(dx, 4.6)  # 4 + 0.1 * 3 / 0.5


def test_override_with_zero_gains():
    f = make_filter()

    x, dx = f.update(15.0, g=0.0, h=0.0)

    check(x, 12.0)  # 12 + 0 * 3
    check(dx, 4.0)  # 4 + 0 * 3 / 0.5


def test_override_applies_to_one_update_only():
    f = make_filter()
    x, dx = f.update(15.0, g=1.0, h=0.1)
    check(x, 15.0)  # 12 + 1.0 * 3
    check(dx, 4.6)  # 4 + 0.1 * 3 / 0.5

    x, dx = f.update(20.0)

    # prediction = 15 + 4.6 * 0.5 = 17.3; residual = 2.7
    check(x, 18.92)  # 17.3 + 0.6 * 2.7
    check(dx, 6.22)  # 4.6 + 0.3 * 2.7 / 0.5
    check(f.g, 0.6)
    check(f.h, 0.3)


def test_very_small_values():
    f = GHFilter(x=1e-12, dx=2e-12, dt=0.5, g=0.6, h=0.3)

    x, dx = f.update(5e-12)

    # prediction = 1e-12 + 2e-12 * 0.5 = 2e-12; residual = 3e-12
    check(x, 3.8e-12)   # 2e-12 + 0.6 * 3e-12
    check(dx, 3.8e-12)  # 2e-12 + 0.3 * 3e-12 / 0.5


def test_very_large_values():
    f = GHFilter(x=1e12, dx=2e12, dt=0.5, g=0.6, h=0.3)

    x, dx = f.update(5e12)

    # prediction = 1e12 + 2e12 * 0.5 = 2e12; residual = 3e12
    check(x, 3.8e12)   # 2e12 + 0.6 * 3e12
    check(dx, 3.8e12)  # 2e12 + 0.3 * 3e12 / 0.5


def test_very_small_time_step_gives_large_derivative():
    f = GHFilter(x=1.0, dx=0.0, dt=1e-12, g=0.5, h=0.25)

    x, dx = f.update(3.0)

    check(x, 2.0)    # 1 + 0.5 * 2
    check(dx, 5e11)  # 0.25 * 2 / 1e-12


def test_very_large_time_step_gives_small_derivative():
    f = GHFilter(x=1.0, dx=0.0, dt=1e12, g=0.5, h=0.25)

    x, dx = f.update(3.0)

    check(x, 2.0)     # 1 + 0.5 * 2
    check(dx, 5e-13)  # 0.25 * 2 / 1e12


def test_array_with_non_unit_time_step_over_two_calls():
    f = GHFilter(x=np.array([10.0, -10.0]), dx=np.array([4.0, -4.0]),
                 dt=0.5, g=0.6, h=0.3)

    x, dx = f.update(np.array([15.0, -15.0]))
    check(x, [13.8, -13.8])  # +/-(12 + 0.6 * 3)
    check(dx, [5.8, -5.8])   # +/-(4 + 0.3 * 3 / 0.5)

    x, dx = f.update(np.array([20.0, -20.0]))
    check(x, [18.68, -18.68])  # +/-(16.7 + 0.6 * 3.3)
    check(dx, [7.78, -7.78])   # +/-(5.8 + 0.3 * 3.3 / 0.5)


# LOOKS WRONG: the class docstring says x[0] is the value, x[1] the first derivative and x[2] the second (by "order"), I would expect x to hold only tracked values with derivatives in dx, because the constructor takes no order and the array example treats x as two independent variables.
# LOOKS WRONG: update() lists the modified member "residual" while the class attributes call the residual "y", I would expect one name, because both describe the difference between measurement and prediction.
# LOOKS WRONG: the example "f.update(array([2,4])" is missing a closing parenthesis, I would expect "f.update(array([2,4]))", because as written it is a syntax error.
