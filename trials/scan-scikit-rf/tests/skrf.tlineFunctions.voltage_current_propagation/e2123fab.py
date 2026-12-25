import numpy as np
import pytest

from skrf.tlineFunctions import voltage_current_propagation

# From the documentation: (v2, i2) is the inverse line ABCD matrix applied to (v1, i1),
# with i1 directed into the line and i2 directed out of it.
#   v2 =  v1*C - z0*i1*S
#   i2 =  i1*C - (v1/z0)*S
# The documentation does not say whether theta is gamma*d or beta*d:
#   theta = gamma*d:  C = cosh(theta),  S = sinh(theta)
#   theta = beta*d:   C = cos(theta),   S = 1j*sin(theta)
# Value tests accept either convention, but v2 and i2 must both follow the same one.

LN2 = np.log(2)  # cosh = (2 + 1/2)/2 = 1.25, sinh = (2 - 1/2)/2 = 0.75
LN3 = np.log(3)  # cosh = (3 + 1/3)/2 = 5/3,  sinh = (3 - 1/3)/2 = 4/3


def propagate(v1, i1, z0, theta):
    v2, i2 = voltage_current_propagation(v1, i1, z0, theta)
    return np.asarray(v2), np.asarray(i2)


def assert_matches_either(v2, i2, gamma_d, beta_d):
    def matches(expected):
        return all(
            np.allclose(np.ravel(got), np.ravel(want), rtol=1e-6, atol=1e-9)
            for got, want in zip((v2, i2), expected)
        )

    assert matches(gamma_d) or matches(beta_d), (
        f"v2={v2}, i2={i2}; expected {gamma_d} (gamma*d) or {beta_d} (beta*d)"
    )


def test_zero_length_returns_input_values():
    # C = 1, S = 0, so v2 = v1 and i2 = i1
    v2, i2 = propagate(3 + 4j, 0.2 - 0.1j, 50.0, 0.0)
    np.testing.assert_allclose(np.ravel(v2), [3 + 4j])
    np.testing.assert_allclose(np.ravel(i2), [0.2 - 0.1j])


def test_real_theta_values():
    v2, i2 = propagate(10.0, 0.1, 50.0, LN2)
    assert_matches_either(
        v2,
        i2,
        # v2 = 10*1.25 - 50*0.1*0.75 = 8.75
        # i2 = 0.1*1.25 - (10/50)*0.75 = -0.025
        gamma_d=(8.75, -0.025),
        # cos(ln2) = 0.7692389, sin(ln2) = 0.6389613
        # v2 = 10*0.7692389 - 1j*5*0.6389613 = 7.692389 - 3.194807j
        # i2 = 0.1*0.7692389 - 1j*0.2*0.6389613 = 0.07692389 - 0.12779226j
        beta_d=(
            10 * np.cos(LN2) - 5j * np.sin(LN2),
            0.1 * np.cos(LN2) - 0.2j * np.sin(LN2),
        ),
    )


def test_imaginary_theta_values():
    v2, i2 = propagate(10.0, 0.1, 50.0, 1j * np.pi / 2)
    assert_matches_either(
        v2,
        i2,
        # C = 0, S = 1j
        # v2 = -1j*50*0.1 = -5j,  i2 = -1j*10/50 = -0.2j
        gamma_d=(-5j, -0.2j),
        # C = cosh(pi/2) = 2.5091785, S = -sinh(pi/2) = -2.3012989
        # v2 = 10*C + 5*2.3012989,  i2 = 0.1*C + 0.2*2.3012989
        beta_d=(
            10 * np.cosh(np.pi / 2) + 5 * np.sinh(np.pi / 2),
            0.1 * np.cosh(np.pi / 2) + 0.2 * np.sinh(np.pi / 2),
        ),
    )


def test_array_inputs_with_2d_theta():
    v1 = np.array([10.0, 20j])
    i1 = np.array([0.1, 0.2])
    z0 = np.array([50.0, 100.0])
    theta = np.array([[0.0, LN2, LN3], [LN3, 0.0, LN2]])

    v2, i2 = propagate(v1, i1, z0, theta)

    assert v2.shape == (2, 3)
    assert i2.shape == (2, 3)

    # row 0: v1=10, z0*i1=5, v1/z0=0.2
    #   ln3: v2 = 10*5/3 - 5*4/3 = 10,  i2 = 0.1*5/3 - 0.2*4/3 = -0.1
    # row 1: v1=20j, z0*i1=20, v1/z0=0.2j
    #   ln3: v2 = 20j*5/3 - 20*4/3 = -80/3 + 100j/3,  i2 = 0.2*5/3 - 0.2j*4/3 = 1/3 - 4j/15
    #   ln2: v2 = 20j*1.25 - 20*0.75 = -15 + 25j,      i2 = 0.2*1.25 - 0.2j*0.75 = 0.25 - 0.15j
    gamma_d = (
        np.array([[10, 8.75, 10], [-80 / 3 + 100j / 3, 20j, -15 + 25j]]),
        np.array([[0.1, -0.025, -0.1], [1 / 3 - 4j / 15, 0.2, 0.25 - 0.15j]]),
    )
    # beta*d: v2 = v1*cos - 1j*z0*i1*sin,  i2 = i1*cos - 1j*(v1/z0)*sin, row by row
    c, s = np.cos(theta), np.sin(theta)
    beta_d = (
        v1[:, None] * c - 1j * (z0 * i1)[:, None] * s,
        i1[:, None] * c - 1j * (v1 / z0)[:, None] * s,
    )
    assert_matches_either(v2, i2, gamma_d, beta_d)


def test_matched_wave_only_picks_up_propagation_factor():
    # v1 = z0*i1 is a pure forward wave: v2 = v1*(C - S), i2 = i1*(C - S)
    z0 = 50 - 5j
    i1 = 0.1 + 0.02j
    v1 = z0 * i1
    theta = 0.3 + 1.1j
    v2, i2 = propagate(v1, i1, z0, theta)
    # gamma*d: C - S = exp(-theta);  beta*d: C - S = exp(-1j*theta)
    a, b = np.exp(-theta), np.exp(-1j * theta)
    assert_matches_either(v2, i2, (v1 * a, i1 * a), (v1 * b, i1 * b))


def test_complex_theta_and_complex_z0_values():
    v1, i1, z0, theta = 2 - 1j, 0.05 + 0.03j, 75 + 10j, 0.2 + 0.7j
    v2, i2 = propagate(v1, i1, z0, theta)

    def expected(c, s):
        # v2 = v1*C - z0*i1*S,  i2 = i1*C - (v1/z0)*S
        return v1 * c - z0 * i1 * s, i1 * c - v1 / z0 * s

    assert_matches_either(
        v2,
        i2,
        expected(np.cosh(theta), np.sinh(theta)),
        expected(np.cos(theta), 1j * np.sin(theta)),
    )


@pytest.mark.parametrize("theta", [0.4, 1.3j, 0.2 + 0.9j])
def test_abcd_determinant_invariant(theta):
    # C**2 - S**2 = 1, hence v2**2 - (z0*i2)**2 = v1**2 - (z0*i1)**2
    v1, i1, z0 = 3 + 2j, 0.04 - 0.01j, 60 + 4j
    v2, i2 = propagate(v1, i1, z0, theta)
    np.testing.assert_allclose(
        np.ravel(v2**2 - (z0 * i2) ** 2), [v1**2 - (z0 * i1) ** 2]
    )


def test_two_sections_equal_one_combined_section():
    v1, i1, z0 = 1 + 1j, 0.02 - 0.03j, 50.0
    t1, t2 = 0.1 + 0.5j, 0.3 + 0.8j
    va, ia = propagate(v1, i1, z0, t1)
    vb, ib = propagate(va, ia, z0, t2)
    vc, ic = propagate(v1, i1, z0, t1 + t2)
    np.testing.assert_allclose(vb, vc)
    np.testing.assert_allclose(ib, ic)


def test_negative_theta_undoes_propagation():
    v1, i1, z0, theta = 5 - 2j, 0.1j, 40.0, 0.25 + 1.2j
    v2, i2 = propagate(v1, i1, z0, theta)
    v0, i0 = propagate(v2, i2, z0, -theta)
    np.testing.assert_allclose(np.ravel(v0), [v1])
    np.testing.assert_allclose(np.ravel(i0), [i1], atol=1e-12)

# LOOKS WRONG: "Give voltage v2 and current i1 at theta", I would expect "v2 and current i2", since i1 is the given current at theta=0 and the returned current is i2.

# NOT SETTLED: whether theta is gamma*d (cosh/sinh, lossless theta imaginary) or beta*d (cos/sin, lossless theta real); which definition of "electrical length" does the function use?
