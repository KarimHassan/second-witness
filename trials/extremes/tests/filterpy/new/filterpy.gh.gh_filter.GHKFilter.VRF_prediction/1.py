import numpy as np
import pytest

from filterpy.gh.gh_filter import GHKFilter


# Equations of the g-h-k filter (Brookner, the reference cited by the class):
#   ddx_pred = ddx
#   dx_pred  = dx + ddx*dt
#   x_pred   = x + dx*dt + 0.5*ddx*dt**2
#   y        = z - x_pred
#   x        = x_pred   + g*y
#   dx       = dx_pred  + h*y/dt
#   ddx      = ddx_pred + 2*k*y/dt**2


def make_filter(scale=1.0):
    return GHKFilter(x=1.0 * scale, dx=2.0 * scale, ddx=4.0 * scale,
                     dt=0.5, g=0.5, h=0.25, k=0.125)


def close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-9)


def check_state(f, x, dx, ddx):
    close(f.x, x)
    close(f.dx, dx)
    close(f.ddx, ddx)


def check_prediction(f, x, dx, ddx):
    close(f.x_prediction, x)
    close(f.dx_prediction, dx)
    close(f.ddx_prediction, ddx)


def test_update_state():
    f = make_filter()
    f.update(5.0)
    # x_pred = 1 + 2*0.5 + 0.5*4*0.25 = 2.5; y = 5 - 2.5 = 2.5
    # x   = 2.5 + 0.5*2.5 = 3.75
    # dx  = (2 + 4*0.5) + 0.25*2.5/0.5 = 5.25
    # ddx = 4 + 2*0.125*2.5/0.25 = 6.5
    check_state(f, 3.75, 5.25, 6.5)


def test_update_predictions_residual_and_measurement():
    f = make_filter()
    f.update(5.0)
    # x_pred = 1 + 2*0.5 + 0.5*4*0.25 = 2.5; dx_pred = 2 + 4*0.5 = 4; ddx_pred = 4
    check_prediction(f, 2.5, 4.0, 4.0)
    close(f.y, 2.5)  # 5 - 2.5
    close(f.z, 5.0)


def test_update_measurement_equal_to_prediction():
    f = make_filter()
    f.update(2.5)  # z = x_pred, so y = 0 and the state equals the prediction
    assert f.y == 0.0
    check_state(f, 2.5, 4.0, 4.0)


def test_update_negative_residual():
    f = make_filter()
    f.update(0.5)
    # y = 0.5 - 2.5 = -2
    # x = 2.5 - 0.5*2 = 1.5; dx = 4 - 0.25*2/0.5 = 3; ddx = 4 - 2*0.125*2/0.25 = 2
    close(f.y, -2.0)
    check_state(f, 1.5, 3.0, 2.0)


def test_update_with_all_gains_given():
    f = make_filter()
    f.update(5.0, g=1.0, h=0.5, k=0.25)
    # y = 2.5; x = 2.5 + 1*2.5 = 5; dx = 4 + 0.5*2.5/0.5 = 6.5
    # ddx = 4 + 2*0.25*2.5/0.25 = 9
    check_state(f, 5.0, 6.5, 9.0)


@pytest.mark.parametrize(
    "gains, expected",
    [
        ({"g": 1.0}, (5.0, 5.25, 6.5)),   # x = 2.5 + 1*2.5
        ({"h": 0.5}, (3.75, 6.5, 6.5)),   # dx = 4 + 0.5*2.5/0.5
        ({"k": 0.25}, (3.75, 5.25, 9.0)),  # ddx = 4 + 2*0.25*2.5/0.25
    ],
)
def test_update_with_one_gain_given(gains, expected):
    f = make_filter()
    f.update(5.0, **gains)
    check_state(f, *expected)


def test_update_second_call():
    f = make_filter()
    f.update(5.0)  # state is now (3.75, 5.25, 6.5)
    f.update(10.0)
    # x_pred = 3.75 + 5.25*0.5 + 0.5*6.5*0.25 = 7.1875
    # dx_pred = 5.25 + 6.5*0.5 = 8.5; ddx_pred = 6.5
    check_prediction(f, 7.1875, 8.5, 6.5)
    close(f.y, 2.8125)  # 10 - 7.1875
    close(f.z, 10.0)
    # x   = 7.1875 + 0.5*2.8125 = 8.59375
    # dx  = 8.5 + 0.25*2.8125/0.5 = 9.90625
    # ddx = 6.5 + 2*0.125*2.8125/0.25 = 9.3125
    check_state(f, 8.59375, 9.90625, 9.3125)


def test_update_second_call_with_new_gains():
    f = make_filter()
    f.update(5.0)
    f.update(10.0, g=0.8, h=0.5, k=0.25)
    # y = 2.8125 (as above)
    # x   = 7.1875 + 0.8*2.8125 = 9.4375
    # dx  = 8.5 + 0.5*2.8125/0.5 = 11.3125
    # ddx = 6.5 + 2*0.25*2.8125/0.25 = 12.125
    check_state(f, 9.4375, 11.3125, 12.125)


def test_update_array_state():
    f = GHKFilter(x=np.array([1.0, -1.0]), dx=np.array([2.0, 0.0]),
                  ddx=np.array([4.0, 8.0]), dt=0.5, g=0.5, h=0.25, k=0.125)
    f.update(np.array([5.0, 3.0]))
    # element 0: as in test_update_state
    # element 1: x_pred = -1 + 0 + 0.5*8*0.25 = 0; dx_pred = 4; y = 3
    #   x = 0 + 0.5*3 = 1.5; dx = 4 + 0.25*3/0.5 = 5.5; ddx = 8 + 2*0.125*3/0.25 = 11
    check_prediction(f, [2.5, 0.0 + 0.0], [4.0, 4.0], [4.0, 8.0])
    close(f.y, [2.5, 3.0])
    check_state(f, [3.75, 1.5], [5.25, 5.5], [6.5, 11.0])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_update_very_small_and_very_large_values(scale):
    f = make_filter(scale)
    f.update(5.0 * scale)
    # The filter is linear in x, dx, ddx and z, so every result of
    # test_update_state is multiplied by scale.
    check_prediction(f, 2.5 * scale, 4.0 * scale, 4.0 * scale)
    close(f.y, 2.5 * scale)
    check_state(f, 3.75 * scale, 5.25 * scale, 6.5 * scale)


# LOOKS WRONG: update() is summarized as a "g-h filter" step, I would expect "g-h-k filter", since it takes k and belongs to GHKFilter.
# LOOKS WRONG: x is described as holding x[0], x[1], x[2] with 0.0 assumed for higher terms, I would expect x to hold only the tracked value, since dx and ddx are separate required arguments.
# NOT SETTLED: whether g, h, k passed to update() apply to that call only or replace the stored gains, which should it be?
# NOT SETTLED: what update() returns, if anything, is not stated; should callers read the result only from the attributes?
