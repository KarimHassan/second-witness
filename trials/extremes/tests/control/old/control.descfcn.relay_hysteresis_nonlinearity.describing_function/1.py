import numpy as np
import pytest

from control.descfcn import relay_hysteresis_nonlinearity


def df(b, c, A):
    return complex(relay_hysteresis_nonlinearity(b, c).describing_function(A))


def check(actual, expected):
    assert actual.real == pytest.approx(expected.real, rel=1e-9, abs=1e-12)
    assert actual.imag == pytest.approx(expected.imag, rel=1e-9, abs=1e-12)


def test_unit_relay_amplitude_two():
    # FBS2e Ex. 10.12: N = 4b/(pi A) * (sqrt(1 - c^2/A^2) - j c/A)
    # b=1, c=1, A=2: (2/pi) * (sqrt(3)/2 - j/2) = sqrt(3)/pi - j/pi
    check(df(1, 1, 2), complex(np.sqrt(3) / np.pi, -1 / np.pi))


def test_three_four_five_case():
    # b=2, c=3, A=5: (8/(5 pi)) * (4/5 - j 3/5) = 32/(25 pi) - j 24/(25 pi)
    check(df(2, 3, 5), complex(32 / (25 * np.pi), -24 / (25 * np.pi)))


def test_docstring_parameters():
    # b=1, c=2, A=4: (1/pi) * (sqrt(3)/2 - j/2)
    check(df(1, 2, 4), complex(np.sqrt(3) / (2 * np.pi), -1 / (2 * np.pi)))


def test_non_integer_parameters():
    # b=0.5, c=0.3, A=0.5: c/A = 0.6, sqrt(1 - 0.36) = 0.8
    # 4*0.5/(0.5 pi) = 4/pi, so N = 3.2/pi - j 2.4/pi
    check(df(0.5, 0.3, 0.5), complex(3.2 / np.pi, -2.4 / np.pi))


@pytest.mark.parametrize("A", [1.01, 1.5, 3.0, 10.0, 100.0])
def test_magnitude_is_4b_over_pi_A(A):
    # |sqrt(1 - r^2) - j r| = 1, so |N| = 4b/(pi A), here b=3
    assert abs(df(3, 1, A)) == pytest.approx(12 / (np.pi * A), rel=1e-9)


@pytest.mark.parametrize("A", [2.5, 4.0, 20.0])
def test_phase_lags_by_asin_c_over_A(A):
    # arg(sqrt(1 - r^2) - j r) = -asin(r), with r = c/A = 2/A
    assert np.angle(df(1, 2, A)) == pytest.approx(-np.arcsin(2 / A), rel=1e-9)


def test_linear_in_b():
    # N is proportional to b: N(b=7) = 7 * N(b=1)
    check(df(7, 1, 3), 7 * df(1, 1, 3))


def test_joint_scaling_of_c_and_A():
    # c/A is unchanged and 4b/(pi A) is divided by 10
    check(df(1, 10, 30), df(1, 1, 3) / 10)


def test_large_amplitude_approaches_ideal_relay():
    # c/A = 1e-6, so N is about 4b/(pi A) = 4/(pi * 1e6)
    value = df(1, 1, 1e6)
    assert value.real == pytest.approx(4 / (np.pi * 1e6), rel=1e-6)
    # imag = -4bc/(pi A^2) = -4/(pi * 1e12)
    assert value.imag == pytest.approx(-4 / (np.pi * 1e12), rel=1e-6)


@pytest.mark.parametrize("b, c, A", [(1, 2, 3), (2.5, 0.5, 4), (1, 1, 1.2)])
def test_matches_first_harmonic_of_simulated_relay(b, c, A):
    n = 100000
    theta = 2 * np.pi * (np.arange(n) + 0.5) / n
    x = A * np.sin(theta)
    y = np.empty(n)
    state = -b
    # first pass settles the hysteresis state, second pass records output
    for _ in range(2):
        for i, xi in enumerate(x):
            if xi > c:
                state = b
            elif xi < -c:
                state = -b
            y[i] = state
    # N = (sine coefficient + j * cosine coefficient) / A
    expected = complex(2 * np.mean(y * np.sin(theta)),
                       2 * np.mean(y * np.cos(theta))) / A
    actual = df(b, c, A)
    assert actual.real == pytest.approx(expected.real, abs=1e-3)
    assert actual.imag == pytest.approx(expected.imag, abs=1e-3)


def test_result_does_not_depend_on_relay_state():
    nl = relay_hysteresis_nonlinearity(1, 2)
    nl(5)  # switch on
    on = complex(nl.describing_function(4))
    nl(-5)  # switch off
    off = complex(nl.describing_function(4))
    # b=1, c=2, A=4: (1/pi) * (sqrt(3)/2 - j/2)
    expected = complex(np.sqrt(3) / (2 * np.pi), -1 / (2 * np.pi))
    check(on, expected)
    check(off, expected)


# LOOKS WRONG: describing_function returns "float", I would expect complex, because hysteresis causes a phase lag and N has the imaginary part -4bc/(pi A^2).
# LOOKS WRONG: c is the "width of hysteresis region", I would expect half-width (or switching threshold), because the region -c <= x <= c has width 2c.

# NOT SETTLED: for amplitudes 0 < A < c the relay never switches; should describing_function return NaN, zero, or raise an error?
