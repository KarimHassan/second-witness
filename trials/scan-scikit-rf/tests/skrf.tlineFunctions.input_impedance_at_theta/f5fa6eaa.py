import numpy as np
import pytest

from skrf.tlineFunctions import input_impedance_at_theta

# The documentation does not say whether the phase of a line is carried by the
# real part of theta (theta = beta*l) or the imaginary part (theta = gamma*l).
# Both are accepted, but one choice must hold consistently.
# theta is taken to be in radians.


def phase_unit():
    """Return 1 if theta = beta*l, or 1j if theta = gamma*l."""
    for unit in (1, 1j):
        zin = input_impedance_at_theta(50, 100, unit * np.pi / 4)
        # 50*(100 + 50j)/(50 + 100j) = (100 + 50j)/(1 + 2j) = 40 - 30j
        if np.isclose(zin, 40 - 30j):
            return unit
    pytest.fail("neither theta convention gives 40-30j for an eighth-wave line")


def test_zero_length_returns_load():
    # tan(0) = 0, so zin = z0*zl/z0 = zl = 30 + 40j
    assert np.isclose(input_impedance_at_theta(50, 30 + 40j, 0), 30 + 40j)


@pytest.mark.parametrize("theta", [0.3, 1.2, 0.7j, 0.2 + 0.9j])
def test_matched_load_is_independent_of_length(theta):
    # zl = z0 gives no reflection, so zin = z0 = 75
    assert np.isclose(input_impedance_at_theta(75, 75, theta), 75)


def test_eighth_wave_resistive_load():
    u = phase_unit()
    # 50*(100 + 50j)/(50 + 100j) = 40 - 30j
    assert np.isclose(input_impedance_at_theta(50, 100, u * np.pi / 4), 40 - 30j)


def test_quarter_wave_inverts_load():
    u = phase_unit()
    # z0**2/zl = 2500/100 = 25
    assert np.isclose(input_impedance_at_theta(50, 100, u * np.pi / 2), 25)


def test_quarter_wave_complex_load():
    u = phase_unit()
    # 2500/(30 + 40j) = 2500*(30 - 40j)/2500 = 30 - 40j
    zin = input_impedance_at_theta(50, 30 + 40j, u * np.pi / 2)
    assert np.isclose(zin, 30 - 40j)


def test_half_wave_repeats_load():
    u = phase_unit()
    # tan(pi) = 0, so zin = zl = 20 - 35j
    zin = input_impedance_at_theta(50, 20 - 35j, u * np.pi)
    assert np.isclose(zin, 20 - 35j)


def test_shorted_eighth_wave_is_inductive():
    u = phase_unit()
    # j*z0*tan(pi/4) = 50j
    assert np.isclose(input_impedance_at_theta(50, 0, u * np.pi / 4), 50j)


def test_lossy_quarter_wave():
    u = phase_unit()
    # gamma*l = a + j*x with a = 0.5, x = pi/2, written in the detected convention
    theta = u * (np.pi / 2 - 0.5j)
    # gamma_load = (100 - 50)/(100 + 50) = 1/3
    # gamma_in = (1/3)*exp(-2*0.5)*exp(-j*pi) = -exp(-1)/3 = -0.122626
    # zin = 50*(1 - 0.122626)/(1 + 0.122626) = 39.077
    gamma_in = -np.exp(-1) / 3
    expected = 50 * (1 + gamma_in) / (1 - (gamma_in))
    assert np.isclose(input_impedance_at_theta(50, 100, theta), expected)


def test_cascaded_sections_add():
    z0, zl = 50, 20 + 15j
    first = input_impedance_at_theta(z0, zl, 0.4)
    # two sections of 0.4 and 0.7 are one section of 0.4 + 0.7 = 1.1
    both = input_impedance_at_theta(z0, first, 0.7)
    assert np.isclose(both, input_impedance_at_theta(z0, zl, 1.1))


def test_impedance_scaling():
    base = input_impedance_at_theta(50, 20 + 15j, 0.6)
    # the formula is homogeneous: doubling z0 and zl doubles zin
    scaled = input_impedance_at_theta(100, 40 + 30j, 0.6)
    assert np.isclose(scaled, 2 * base)


def test_array_theta():
    u = phase_unit()
    theta = u * np.array([0, np.pi / 4, np.pi / 2])
    # zero length: 100; eighth wave: 40 - 30j; quarter wave: 2500/100 = 25
    expected = np.array([100, 40 - 30j, 25])
    np.testing.assert_allclose(
        input_impedance_at_theta(50, 100, theta), expected, atol=1e-9
    )


def test_array_loads_and_z0():
    u = phase_unit()
    z0 = np.array([50, 75])
    zl = np.array([100, 150])
    # quarter wave: 50**2/100 = 25, 75**2/150 = 37.5
    np.testing.assert_allclose(
        input_impedance_at_theta(z0, zl, u * np.pi / 2), [25, 37.5], atol=1e-9
    )

# NOT SETTLED: the meaning of complex theta is not stated, so is it beta*l (loss as a negative imaginary part) or gamma*l (phase as the imaginary part)?
# NOT SETTLED: the unit of theta is not stated (these tests assume radians), so is it radians or degrees?
