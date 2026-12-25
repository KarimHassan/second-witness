import numpy as np
import pytest

from skrf.network import s2h

S_DEFS = ["power", "pseudo", "traveling"]


def _stack(matrix, nfreq=1):
    return np.array([matrix] * nfreq, dtype=complex)


def _check(actual, expected):
    actual = np.asarray(actual)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)


def _s_from_h(h, z0, s_def):
    """Build S from a known H using the textbook wave definitions.

    H is defined by [V1, I2] = H [I1, V2], with currents into the ports.
    With independent variables x = [I1, V2]:
        V = [[h11, h12], [0, 1]] x
        I = [[1, 0], [h21, h22]] x
    Then a = A x, b = B x and S = B A^-1.

    power:     a = (V + Z I) / (2 sqrt(Re Z)),  b = (V - Z* I) / (2 sqrt(Re Z))
    pseudo:    a = k (V + Z I),  b = k (V - Z I),  k = sqrt(Re Z) / (2 |Z|)
    traveling: a = (V + Z I) / (2 sqrt(Z)),     b = (V - Z I) / (2 sqrt(Z))
    """
    s = np.zeros_like(h, dtype=complex)
    for f in range(h.shape[0]):
        v = np.array([[h[f, 0, 0], h[f, 0, 1]], [0, 1]], dtype=complex)
        i = np.array([[1, 0], [h[f, 1, 0], h[f, 1, 1]]], dtype=complex)
        z = np.diag(z0[f])
        if s_def == "power":
            k = np.diag(1 / (2 * np.sqrt(z0[f].real)))
            a = k @ (v + z @ i)
            b = k @ (v - z.conj() @ i)
        else:
            if s_def == "pseudo":
                k = np.diag(np.sqrt(z0[f].real) / (2 * np.abs(z0[f])))
            else:
                k = np.diag(1 / (2 * np.sqrt(z0[f])))
            a = k @ (v + z @ i)
            b = k @ (v - z @ i)
        s[f] = b @ np.linalg.inv(a)
    return s


def test_matched_isolated_ports_default_z0():
    s = _stack([[0, 0], [0, 0]])
    # Each port looks like 50 ohm with no coupling:
    # h11 = 50, h12 = 0, h21 = 0, h22 = 1/50 = 0.02
    expected = _stack([[50, 0], [0, 0.02]])
    _check(s2h(s), expected)


def test_ideal_thru():
    s = _stack([[0, 1], [1, 0]])
    # V1 = V2 and I1 = -I2, so h11 = 0, h12 = 1, h21 = -1, h22 = 0
    expected = _stack([[0, 1], [-1, 0]])
    _check(s2h(s, z0=50), expected)


def test_series_resistor():
    # 100 ohm series: S11 = 100/(100+2*50) = 0.5, S21 = 2*50/(100+2*50) = 0.5
    s = _stack([[0.5, 0.5], [0.5, 0.5]])
    # V1 = 100 I1 + V2 and I2 = -I1
    expected = _stack([[100, 1], [-1, 0]])
    _check(s2h(s, z0=50), expected)


def test_shunt_resistor():
    # 25 ohm shunt: S11 = -50/(2*25+50) = -0.5, S21 = 2*25/(2*25+50) = 0.5
    s = _stack([[-0.5, 0.5], [0.5, -0.5]])
    # V1 = V2 and I2 = -I1 + V2/25, so h22 = 1/25 = 0.04
    expected = _stack([[0, 1], [-1, 0.04]])
    _check(s2h(s, z0=50), expected)


def test_unequal_isolated_loads():
    s = _stack([[0.5, 0], [0, -0.5]])
    # h11 = 50*(1+0.5)/(1-0.5) = 150
    # Z2 = 50*(1-0.5)/(1+0.5) = 50/3, so h22 = 3/50 = 0.06
    expected = _stack([[150, 0], [0, 0.06]])
    _check(s2h(s, z0=50), expected)


def test_unilateral_amplifier_is_not_transposed():
    s = _stack([[0, 0], [2, 0]])
    # b1 = 0, so V1 = 50 I1 and a1 = sqrt(50) I1
    # V2 = sqrt(50) (a2 + 2 a1), I2 = (a2 - 2 a1)/sqrt(50)
    # Eliminating a2: I2 = V2/50 - 4 I1
    expected = _stack([[50, 0], [-4, 0.02]])
    _check(s2h(s, z0=50), expected)


def test_nondefault_scalar_z0():
    s = _stack([[0, 0], [0, 0]])
    # h11 = 75, h22 = 1/75
    expected = _stack([[75, 0], [0, 1 / 75]])
    _check(s2h(s, z0=75), expected)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_thru_between_unequal_real_port_impedances(s_def):
    # S11 = (75-50)/(75+50) = 0.2, S22 = -0.2
    # S21 = S12 = 2*sqrt(50*75)/(50+75)
    t = 2 * np.sqrt(50 * 75) / 125
    s = _stack([[0.2, t], [t, -0.2]], nfreq=3)
    z0 = np.array([[50, 75]] * 3)
    # A thru has V1 = V2 and I1 = -I2 whatever the reference impedances
    expected = _stack([[0, 1], [-1, 0]], nfreq=3)
    _check(s2h(s, z0=z0, s_def=s_def), expected)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_per_port_z0_vector(s_def):
    s = _stack([[0, 0], [0, 0]], nfreq=3)
    # Port 1 is 50 ohm, so h11 = 50; port 2 is 75 ohm, so h22 = 1/75
    expected = _stack([[50, 0], [0, 1 / 75]], nfreq=3)
    _check(s2h(s, z0=np.array([50, 75]), s_def=s_def), expected)


def test_frequency_points_are_converted_independently():
    s = np.array(
        [
            [[0, 0], [0, 0]],          # matched loads
            [[0, 1], [1, 0]],          # thru
            [[0.5, 0.5], [0.5, 0.5]],  # 100 ohm series resistor
        ],
        dtype=complex,
    )
    # Values as derived for each of the three circuits at z0 = 50
    expected = np.array(
        [
            [[50, 0], [0, 0.02]],
            [[0, 1], [-1, 0]],
            [[100, 1], [-1, 0]],
        ],
        dtype=complex,
    )
    _check(s2h(s, z0=50), expected)


def test_complex_z0_matched_power_waves():
    z = 40 + 30j
    s = _stack([[0, 0], [0, 0]])
    # Power waves: b = 0 means V = conj(z0) I
    # h11 = 40-30j, h22 = 1/(40-30j) = (40+30j)/2500 = 0.016+0.012j
    expected = _stack([[40 - 30j, 0], [0, 0.016 + 0.012j]])
    _check(s2h(s, z0=z, s_def="power"), expected)


@pytest.mark.parametrize("s_def", ["pseudo", "traveling"])
def test_complex_z0_matched_pseudo_and_traveling_waves(s_def):
    z = 40 + 30j
    s = _stack([[0, 0], [0, 0]])
    # b = 0 means V = z0 I
    # h11 = 40+30j, h22 = 1/(40+30j) = (40-30j)/2500 = 0.016-0.012j
    expected = _stack([[40 + 30j, 0], [0, 0.016 - 0.012j]])
    _check(s2h(s, z0=z, s_def=s_def), expected)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_general_two_port_with_complex_per_port_frequency_dependent_z0(s_def):
    h = np.array(
        [
            [[30 + 5j, 0.1 - 0.02j], [20 - 8j, 0.01 + 0.003j]],
            [[80 - 25j, 0.5 + 0.1j], [-3 + 2j, 0.04 - 0.01j]],
        ]
    )
    z0 = np.array([[40 + 30j, 75 - 10j], [55 - 20j, 25 + 15j]])
    # S is computed from the known h by the definitions in _s_from_h,
    # so the expected result is h itself
    s = _s_from_h(h, z0, s_def)
    _check(s2h(s, z0=z0, s_def=s_def), h)


# NOT SETTLED: the signature shows only `S_DEF_DEFAULT` for `s_def`, and the definition changes the result for complex `z0`; which of 'power', 'pseudo' or 'traveling' is the default?
