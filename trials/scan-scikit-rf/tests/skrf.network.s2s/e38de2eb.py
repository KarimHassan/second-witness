import numpy as np
import pytest

from skrf.network import s2s

DEFS = ["power", "pseudo", "traveling"]
Z0 = 30 + 40j  # |Z0| = 50, Re(Z0) = 30


def one_port(value):
    return np.array([[[value]]], dtype=complex)


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


def waves_s(z, z0, s_def):
    """S of a network with impedance matrix z, from V = z I.

    power (Kurokawa): a = (V + Z0 I) / (2 sqrt(Re Z0))
                      b = (V - conj(Z0) I) / (2 sqrt(Re Z0))
    pseudo (Marks):   a = sqrt(Re Z0) / (2 |Z0|) * (V + Z0 I)
                      b = sqrt(Re Z0) / (2 |Z0|) * (V - Z0 I)
    """
    z0 = np.asarray(z0, dtype=complex)
    g = np.diag(z0)
    if s_def == "power":
        f = np.diag(1 / (2 * np.sqrt(z0.real)))
        a = f @ (z + g)
        b = f @ (z - g.conj())
    else:
        f = np.diag(np.sqrt(z0.real) / (2 * np.abs(z0)))
        a = f @ (z + g)
        b = f @ (z - g)
    return b @ np.linalg.inv(a)


@pytest.mark.parametrize(
    "zl, power, pseudo",
    [
        (
            100,
            # (100 - (30-40j)) / (100 + 30+40j) = (70+40j)/(130+40j) = (107+24j)/185
            (107 + 24j) / 185,
            # (100 - (30+40j)) / (130+40j) = (70-40j)/(130+40j) = (15-16j)/37
            (15 - 16j) / 37,
        ),
        (
            30 - 40j,
            # conjugate match: (30-40j - (30-40j)) / 60 = 0
            0,
            # (30-40j - (30+40j)) / (30-40j + 30+40j) = -80j/60 = -4j/3
            -4j / 3,
        ),
        (
            30 + 40j,
            # (30+40j - (30-40j)) / (60+80j) = 80j/(60+80j) = 0.64+0.48j
            0.64 + 0.48j,
            # matched to Z0: 0 / (60+80j) = 0
            0,
        ),
        (
            0.001 + 0j,
            # (0.001 - 30 + 40j) / (0.001 + 30 + 40j)
            (-29.999 + 40j) / (30.001 + 40j),
            # (0.001 - 30 - 40j) / (0.001 + 30 + 40j)
            (-29.999 - 40j) / (30.001 + 40j),
        ),
    ],
)
def test_one_port_power_pseudo_conversion(zl, power, pseudo):
    z0 = np.array([[Z0]])
    check(s2s(one_port(power), z0, "pseudo", "power"), one_port(pseudo))
    check(s2s(one_port(pseudo), z0, "power", "pseudo"), one_port(power))


def test_scalar_z0():
    # load 100 ohm: power (107+24j)/185, pseudo (15-16j)/37 (see above)
    out = s2s(one_port((107 + 24j) / 185), Z0, "pseudo", "power")
    check(out, one_port((15 - 16j) / 37))


def test_multiple_frequencies_use_their_own_z0():
    z0 = np.array([[30 + 40j], [50 + 0j]])
    # f0: load 100, Z0=30+40j -> power (107+24j)/185
    # f1: load 100, Z0=50     -> (100-50)/(100+50) = 1/3
    s = np.array([[[(107 + 24j) / 185]], [[1 / 3]]])
    # f0: pseudo (15-16j)/37; f1: real Z0, unchanged 1/3
    expected = np.array([[[(15 - 16j) / 37]], [[1 / 3]]])
    check(s2s(s, z0, "pseudo", "power"), expected)


def test_two_port_equal_complex_z0_pseudo_to_power():
    z = np.array([[60 + 10j, 20 - 5j], [20 - 5j, 80 - 30j]])
    z0 = np.array([[Z0, Z0]])
    # Equal ports: the normalisation cancels in b a^-1, so
    # pseudo = (Z - Z0)(Z + Z0)^-1 and power = (Z - conj(Z0))(Z + Z0)^-1
    identity = np.eye(2)
    inv = np.linalg.inv(z + Z0 * identity)
    pseudo = ((z - Z0 * identity) @ inv)[None]
    power = ((z - np.conj(Z0) * identity) @ inv)[None]
    check(s2s(pseudo, z0, "power", "pseudo"), power)
    check(s2s(power, z0, "pseudo", "power"), pseudo)


def test_two_port_unequal_z0_power_to_pseudo():
    z = np.array([[60 + 10j, 20 - 5j], [35 + 15j, 80 - 30j]])
    ports = [30 + 40j, 75 - 20j]
    power = waves_s(z, ports, "power")[None]
    expected = waves_s(z, ports, "pseudo")
    out = s2s(power, np.array([ports]), "pseudo", "power")[0]
    # The arbitrary phase of the pseudo-wave normalisation does not change
    # reflections, transmission magnitudes or the product S12*S21.
    check(np.diag(out), np.diag(expected))
    check(np.abs(out), np.abs(expected))
    check(out[0, 1] * out[1, 0], expected[0, 1] * expected[1, 0])


@pytest.mark.parametrize("old", DEFS)
@pytest.mark.parametrize("new", DEFS)
def test_real_z0_has_no_effect(old, new):
    s = np.array([[[0.1 + 0.2j, 0.3 - 0.1j], [0.5 + 0.4j, -0.2 + 0.1j]]])
    z0 = np.array([[50.0, 75.0]], dtype=complex)
    # stated: only has an effect with a complex port impedance, so output = input
    check(s2s(s.copy(), z0, new, old), s)


@pytest.mark.parametrize("s_def", DEFS)
def test_same_definition_is_identity(s_def):
    s = np.array([[[0.1 + 0.2j, 0.3 - 0.1j], [0.5 + 0.4j, -0.2 + 0.1j]]])
    z0 = np.array([[30 + 40j, 75 - 20j]])
    # same voltages, currents and wave definition -> output = input
    check(s2s(s.copy(), z0, s_def, s_def), s)


@pytest.mark.parametrize("old", DEFS)
@pytest.mark.parametrize("new", DEFS)
def test_round_trip(old, new):
    s = np.array([[[0.1 + 0.2j, 0.3 - 0.1j], [0.5 + 0.4j, -0.2 + 0.1j]]])
    z0 = np.array([[30 + 40j, 75 - 20j]])
    # old -> new -> old describes the same V and I, so it returns the input
    converted = s2s(s.copy(), z0, new, old)
    check(s2s(converted, z0, old, new), s)


# LOOKS WRONG: `s` is documented as "impedance parameters", I would expect "scattering parameters", since the function converts S to S.
# NOT SETTLED: "traveling" is only described as "the initial implementation"; what formulas define its a and b waves for complex z0?
# NOT SETTLED: Marks' pseudo-waves leave the phase of the reference mode voltage free; is it taken as zero at every port, which fixes the phase of S_ij between unequal ports?
