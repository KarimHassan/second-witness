import numpy as np
import pytest

from filterpy.gh.gh_filter import critical_damping_parameters


# Critically damped (fading-memory) gains from Brookner, the cited source:
#   order 2: g = 1 - theta^2,  h = (1 - theta)^2
#   order 3: g = 1 - theta^3,  h = 1.5 (1 - theta^2)(1 - theta),
#            k = 0.5 (1 - theta)^3


def check(got, expected):
    assert len(got) == len(expected)
    np.testing.assert_allclose(got, expected, rtol=1e-9)


@pytest.mark.parametrize(
    "theta, expected",
    [
        # g = 1 - 0.09 = 0.91; h = 0.7^2 = 0.49
        (0.3, (0.91, 0.49)),
        # g = 1 - 0.25 = 0.75; h = 0.5^2 = 0.25
        (0.5, (0.75, 0.25)),
        # g = 1 - 0.81 = 0.19; h = 0.1^2 = 0.01
        (0.9, (0.19, 0.01)),
    ],
)
def test_order_2_values(theta, expected):
    check(critical_damping_parameters(theta, order=2), expected)


@pytest.mark.parametrize(
    "theta, expected",
    [
        # g = 1 - 0.027 = 0.973; h = 1.5 * 0.91 * 0.7 = 0.9555;
        # k = 0.5 * 0.343 = 0.1715
        (0.3, (0.973, 0.9555, 0.1715)),
        # g = 1 - 0.125 = 0.875; h = 1.5 * 0.75 * 0.5 = 0.5625;
        # k = 0.5 * 0.125 = 0.0625
        (0.5, (0.875, 0.5625, 0.0625)),
        # g = 1 - 0.729 = 0.271; h = 1.5 * 0.19 * 0.1 = 0.0285;
        # k = 0.5 * 0.001 = 0.0005
        (0.9, (0.271, 0.0285, 0.0005)),
    ],
)
def test_order_3_values(theta, expected):
    check(critical_damping_parameters(theta, order=3), expected)


def test_default_order_is_2():
    # g = 1 - 0.04 = 0.96; h = 0.8^2 = 0.64
    check(critical_damping_parameters(0.2), (0.96, 0.64))


def test_theta_zero_order_2():
    # g = 1 - 0 = 1; h = 1^2 = 1
    check(critical_damping_parameters(0.0, order=2), (1.0, 1.0))


def test_theta_zero_order_3():
    # g = 1 - 0 = 1; h = 1.5 * 1 * 1 = 1.5; k = 0.5 * 1 = 0.5
    check(critical_damping_parameters(0.0, order=3), (1.0, 1.5, 0.5))


def test_theta_one_order_2():
    # g = 1 - 1 = 0; h = 0^2 = 0
    check(critical_damping_parameters(1.0, order=2), (0.0, 0.0))


def test_theta_one_order_3():
    # g = 1 - 1 = 0; h = 1.5 * 0 * 0 = 0; k = 0.5 * 0 = 0
    check(critical_damping_parameters(1.0, order=3), (0.0, 0.0, 0.0))


def test_second_call_with_new_theta():
    # theta = 0.5: g = 0.75; h = 0.25
    check(critical_damping_parameters(0.5), (0.75, 0.25))
    # theta = 0.8: g = 1 - 0.64 = 0.36; h = 0.2^2 = 0.04
    check(critical_damping_parameters(0.8), (0.36, 0.04))


def test_second_call_with_new_order():
    # order 2, theta = 0.5: g = 0.75; h = 0.25
    check(critical_damping_parameters(0.5, order=2), (0.75, 0.25))
    # order 3: g = 0.875; h = 0.5625; k = 0.0625
    check(critical_damping_parameters(0.5, order=3), (0.875, 0.5625, 0.0625))
    # back to order 2
    check(critical_damping_parameters(0.5, order=2), (0.75, 0.25))


# LOOKS WRONG: "the last error is scaled by theta, the next to last by theta squared", I would expect the last by 1 and the next to last by theta, because the stated weight theta^(t-i) equals 1 at i = t.
# LOOKS WRONG: "k : optimal value for g in the g-h-k filter", I would expect "optimal value for k", because g is already documented as a separate return value.
