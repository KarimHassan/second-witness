import numpy as np
import pytest

from control.descfcn import relay_hysteresis_nonlinearity

# Source named by the documentation (FBS2e, Example 10.12), for A >= c:
#   N(A) = 4b/(pi A) * (sqrt(1 - c^2/A^2) - 1j*c/A)


@pytest.mark.parametrize(
    "b, c, A, expected",
    [
        # 4*1/(2 pi) * (sqrt(1 - 1/4) - 0.5j) = sqrt(3)/pi - 1j/pi
        (1, 1, 2, np.sqrt(3) / np.pi - 1j / np.pi),
        # 4*3/(1 pi) * (sqrt(1 - 0.36) - 0.6j) = 9.6/pi - 7.2j/pi
        (3, 0.6, 1, 9.6 / np.pi - 7.2j / np.pi),
        # 4*2/(5 pi) * (sqrt(1 - 16/25) - 0.8j) = 0.96/pi - 1.28j/pi
        (2, 4, 5, 0.96 / np.pi - 1.28j / np.pi),
        # 4*1/(5 pi) * (sqrt(1 - 4/25) - 0.4j)
        (1, 2, 5, 4 / (5 * np.pi) * (np.sqrt(21) / 5 - 0.4j)),
        # 4*0.5/(0.2 pi) * (sqrt(1 - 0.25) - 0.5j) = 10/pi * (sqrt(3)/2 - 0.5j)
        (0.5, 0.1, 0.2, 10 / np.pi * (np.sqrt(3) / 2 - 0.5j)),
    ],
)
def test_known_values(b, c, A, expected):
    result = relay_hysteresis_nonlinearity(b, c).describing_function(A)
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("A", [1.6, 2.0, 3.7, 10.0, 250.0])
def test_magnitude_and_phase_lag(A):
    b, c = 2.5, 1.5
    result = relay_hysteresis_nonlinearity(b, c).describing_function(A)
    # |N| = 4b/(pi A), since (1 - c^2/A^2) + c^2/A^2 = 1
    assert abs(result) == pytest.approx(4 * b / (np.pi * A), rel=1e-9)
    # arg N = -asin(c/A): the output lags the input
    assert np.angle(result) == pytest.approx(-np.arcsin(c / A), rel=1e-9)


def test_amplitude_just_above_switching_threshold():
    b, c = 1.0, 2.0
    A = c * (1 + 1e-10)
    result = relay_hysteresis_nonlinearity(b, c).describing_function(A)
    # real = 4/(2 pi) * sqrt(2e-10), about 9e-6, tending to 0
    assert result.real == pytest.approx(0, abs=2e-5)
    # imag -> -4b/(pi c) = -2/pi
    assert result.imag == pytest.approx(-2 / np.pi, rel=1e-6)


def test_large_amplitude_approaches_ideal_relay():
    result = relay_hysteresis_nonlinearity(1, 1).describing_function(1e6)
    # 4b/(pi A) = 4e-6/pi
    assert result.real == pytest.approx(4e-6 / np.pi, rel=1e-9)
    # -4bc/(pi A^2) = -4e-12/pi
    assert result.imag == pytest.approx(-4e-12 / np.pi, rel=1e-6)


@pytest.mark.parametrize("b, c, A", [(1, 2, 5), (3, 0.5, 0.8), (0.7, 1, 4)])
def test_matches_first_harmonic_of_documented_hysteresis_loop(b, c, A):
    n = 200000
    theta = 2 * np.pi * (np.arange(n) + 0.5) / n
    x = A * np.sin(theta)

    # Output is b if x > c, -b if x < -c, otherwise it holds its value.
    state = -b
    y = np.empty(n)
    for period in range(2):  # the second period is in steady state
        for i, value in enumerate(x):
            if value > c:
                state = b
            elif value < -c:
                state = -b
            y[i] = state

    # N = (b1 + 1j*a1)/A, with b1, a1 the sine and cosine Fourier coefficients
    b1 = 2 * np.mean(y * np.sin(theta))
    a1 = 2 * np.mean(y * np.cos(theta))
    expected = (b1 + 1j * a1) / A

    result = relay_hysteresis_nonlinearity(b, c).describing_function(A)
    assert result == pytest.approx(expected, rel=1e-4)


# LOOKS WRONG: the return type is stated as float, I would expect complex, because a hysteretic relay has a phase lag and FBS2e gives a nonzero imaginary part -4bc/(pi A^2).
# LOOKS WRONG: c is called the "width of hysteresis region", I would expect "half-width" or "switching threshold", because the region described is -c <= x <= c, whose width is 2c.

# NOT SETTLED: for an amplitude 0 < A < c the relay never switches and the FBS2e formula does not apply; should describing_function return nan, zero or something else, or raise an error?
