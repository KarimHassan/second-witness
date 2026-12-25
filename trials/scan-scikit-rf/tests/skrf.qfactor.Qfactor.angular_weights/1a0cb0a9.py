import numpy as np
import pytest

from skrf.qfactor import Qfactor

F_L = 1.0e9  # Hz
Q_L = 100.0


@pytest.mark.parametrize(
    "f, expected",
    [
        # x = 2*100*(1.000e9 - 1e9)/1e9 = 0 -> 1/(0 + 1) = 1
        (1.000e9, 1.0),
        # x = 2*100*(1.005e9 - 1e9)/1e9 = 1 -> 1/(1 + 1) = 0.5
        (1.005e9, 0.5),
        # x = 2*100*(0.995e9 - 1e9)/1e9 = -1 -> 1/(1 + 1) = 0.5
        (0.995e9, 0.5),
        # x = 2*100*(1.010e9 - 1e9)/1e9 = 2 -> 1/(4 + 1) = 0.2
        (1.010e9, 0.2),
        # x = 2*100*(0.985e9 - 1e9)/1e9 = -3 -> 1/(9 + 1) = 0.1
        (0.985e9, 0.1),
        # x = 2*100*(2e9 - 1e9)/1e9 = 200 -> 1/(40000 + 1) = 1/40001
        (2.0e9, 1.0 / 40001.0),
    ],
)
def test_scalar_values(f, expected):
    assert Qfactor.angular_weights(f, F_L, Q_L) == pytest.approx(expected, rel=1e-9)


def test_array_values_and_shape():
    f = np.array([0.985e9, 0.990e9, 0.995e9, 1.0e9, 1.005e9, 1.010e9, 1.015e9])
    # x = 2*100*(f - 1e9)/1e9 = [-3, -2, -1, 0, 1, 2, 3]
    # W = 1/(x^2 + 1) = [1/10, 1/5, 1/2, 1, 1/2, 1/5, 1/10]
    expected = np.array([0.1, 0.2, 0.5, 1.0, 0.5, 0.2, 0.1])
    w = Qfactor.angular_weights(f, F_L, Q_L)
    assert w.shape == f.shape
    np.testing.assert_allclose(w, expected, rtol=1e-9)


def test_unsorted_frequencies_keep_their_order():
    f = np.array([1.010e9, 1.0e9, 0.995e9])
    # x = [2, 0, -1] -> W = [1/5, 1, 1/2]
    expected = np.array([0.2, 1.0, 0.5])
    np.testing.assert_allclose(
        Qfactor.angular_weights(f, F_L, Q_L), expected, rtol=1e-9
    )


@pytest.mark.parametrize(
    "q, expected",
    [
        # x = 2*50*0.005 = 0.5 -> 1/(0.25 + 1) = 0.8
        (50.0, 0.8),
        # x = 2*100*0.005 = 1 -> 1/(1 + 1) = 0.5
        (100.0, 0.5),
        # x = 2*300*0.005 = 3 -> 1/(9 + 1) = 0.1
        (300.0, 0.1),
    ],
)
def test_dependence_on_q(q, expected):
    assert Qfactor.angular_weights(1.005e9, F_L, q) == pytest.approx(expected, rel=1e-9)


def test_normalised_by_loaded_resonant_frequency():
    # x = 2*100*(2.01e9 - 2e9)/2e9 = 1 -> 1/(1 + 1) = 0.5
    assert Qfactor.angular_weights(2.01e9, 2.0e9, 100.0) == pytest.approx(0.5, rel=1e-9)


def test_independent_of_frequency_unit():
    f_ghz = np.array([0.995, 1.0, 1.010])
    # x = 2*100*(f - 1)/1 = [-1, 0, 2] -> W = [1/2, 1, 1/5]
    expected = np.array([0.5, 1.0, 0.2])
    np.testing.assert_allclose(
        Qfactor.angular_weights(f_ghz, 1.0, Q_L), expected, rtol=1e-9
    )


def test_integer_inputs():
    f = np.array([99, 100, 101, 102])
    # x = 2*50*(f - 100)/100 = [-1, 0, 1, 2] -> W = [1/2, 1, 1/2, 1/5]
    expected = np.array([0.5, 1.0, 0.5, 0.2])
    np.testing.assert_allclose(
        Qfactor.angular_weights(f, 100, 50), expected, rtol=1e-12
    )


def test_proportional_to_rate_of_change_of_circle_angle():
    # A resonance 1/(1 + jx), x = 2*Q_L*(f - f_L)/f_L, traces a circle centred at 0.5.
    # The angle about that centre is -2*atan(x), so its rate of change relative
    # to the value at resonance is 1/(1 + x^2).
    f = np.linspace(0.98e9, 1.02e9, 40001)
    s = 1.0 / (1.0 + 1j * 2.0 * Q_L * (f - F_L) / F_L)
    angle = np.unwrap(np.angle(s - 0.5))
    rate = np.abs(np.gradient(angle, f))
    # |d(angle)/df| at f_L = 2 * 2*Q_L/f_L = 4*100/1e9 = 4e-7 rad/Hz
    relative_rate = rate / 4e-7
    w = Qfactor.angular_weights(f, F_L, Q_L)
    np.testing.assert_allclose(w[1:-1], relative_rate[1:-1], rtol=1e-4)


def test_input_array_not_modified():
    f = np.array([0.995e9, 1.0e9, 1.005e9])
    original = f.copy()
    Qfactor.angular_weights(f, F_L, Q_L)
    np.testing.assert_array_equal(f, original)
