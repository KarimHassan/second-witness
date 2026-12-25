import numpy as np
import pytest

from skrf.network import impedance_mismatch

S_DEFS = ["traveling", "power", "pseudo"]


def _as_stack(s):
    # Accept (2, 2) or (N, 2, 2), since the scalar output shape is not documented.
    s = np.asarray(s)
    assert s.shape[-2:] == (2, 2)
    return s.reshape(-1, 2, 2)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_real_step_up(s_def):
    s = _as_stack(impedance_mismatch(50.0, 75.0, s_def))
    # S11 = (75 - 50) / (75 + 50) = 0.2
    # S22 = (50 - 75) / (50 + 75) = -0.2
    # S21 = S12 = 2 * sqrt(50 * 75) / 125 = 0.979795897...
    t = 2 * np.sqrt(3750.0) / 125.0
    expected = np.array([[[0.2, t], [t, -0.2]]])
    assert s.shape == (1, 2, 2)
    np.testing.assert_allclose(s, expected, rtol=1e-12)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_real_step_down(s_def):
    s = _as_stack(impedance_mismatch(100.0, 25.0, s_def))
    # S11 = (25 - 100) / 125 = -0.6; S22 = 0.6
    # S21 = S12 = 2 * sqrt(100 * 25) / 125 = 100 / 125 = 0.8
    expected = np.array([[[-0.6, 0.8], [0.8, 0.6]]])
    np.testing.assert_allclose(s, expected, rtol=1e-12)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_integer_inputs(s_def):
    s = _as_stack(impedance_mismatch(100, 25, s_def))
    # Same arithmetic as for 100.0 and 25.0: -0.6, 0.8, 0.8, 0.6
    expected = np.array([[[-0.6, 0.8], [0.8, 0.6]]])
    np.testing.assert_allclose(s, expected, rtol=1e-12)


@pytest.mark.parametrize("s_def", S_DEFS)
def test_matched_real_impedances_are_a_through(s_def):
    s = _as_stack(impedance_mismatch(50.0, 50.0, s_def))
    # S11 = S22 = 0 / 100 = 0; S21 = S12 = 2 * 50 / 100 = 1
    expected = np.array([[[0, 1], [1, 0]]])
    np.testing.assert_allclose(s, expected, atol=1e-12)


@pytest.mark.parametrize("s_def", S_DEFS)
@pytest.mark.parametrize("container", [list, np.array])
def test_array_like_real_inputs(s_def, container):
    s = np.asarray(
        impedance_mismatch(container([50.0, 100.0]), container([75.0, 25.0]), s_def)
    )
    # Point 0: S11 = 25 / 125 = 0.2, S21 = 2 * sqrt(3750) / 125
    # Point 1: S11 = -75 / 125 = -0.6, S21 = 2 * sqrt(2500) / 125 = 0.8
    t = 2 * np.sqrt(3750.0) / 125.0
    expected = np.array([[[0.2, t], [t, -0.2]], [[-0.6, 0.8], [0.8, 0.6]]])
    assert s.shape == (2, 2, 2)
    np.testing.assert_allclose(s, expected, rtol=1e-12)


def test_default_is_traveling():
    z1, z2 = 50 + 10j, 75 - 20j
    np.testing.assert_allclose(
        impedance_mismatch(z1, z2),
        impedance_mismatch(z1, z2, s_def="traveling"),
        rtol=1e-12,
    )


def test_power_waves_complex_impedances():
    s = _as_stack(impedance_mismatch(50 + 10j, 75 - 20j, s_def="power"))
    den = 125 - 10j  # z1 + z2
    # S11 = (z2 - conj(z1)) / (z1 + z2) = (75-20j - 50+10j) / den
    s11 = (25 - 10j) / den
    # S22 = (z1 - conj(z2)) / (z1 + z2) = (50+10j - 75-20j) / den
    s22 = (-25 - 10j) / den
    # S21 = S12 = 2 * sqrt(Re z1 * Re z2) / (z1 + z2) = 2 * sqrt(50 * 75) / den
    t = 2 * np.sqrt(3750.0) / den
    expected = np.array([[[s11, t], [t, s22]]])
    np.testing.assert_allclose(s, expected, rtol=1e-12)


def test_power_waves_conjugate_match():
    s = _as_stack(impedance_mismatch(50 + 20j, 50 - 20j, s_def="power"))
    # z2 = conj(z1), so S11 = S22 = 0
    # S21 = S12 = 2 * sqrt(50 * 50) / (50+20j + 50-20j) = 100 / 100 = 1
    expected = np.array([[[0, 1], [1, 0]]])
    np.testing.assert_allclose(s, expected, atol=1e-12)


def test_pseudo_waves_complex_reflections():
    s = _as_stack(impedance_mismatch(50 + 10j, 75 - 20j, s_def="pseudo"))
    # S11 = (z2 - z1) / (z2 + z1) = (25 - 30j) / (125 - 10j); S22 = -S11
    s11 = (25 - 30j) / (125 - 10j)
    np.testing.assert_allclose(s[0, 0, 0], s11, rtol=1e-12)
    np.testing.assert_allclose(s[0, 1, 1], -s11, rtol=1e-12)


def test_pseudo_waves_complex_transmissions():
    z1, z2 = 50 + 10j, 75 - 20j
    s = _as_stack(impedance_mismatch(z1, z2, s_def="pseudo"))
    # From Marks & Williams, with v = v1 = v2 and i1 = -i2 at the junction:
    # |S21| = 2 * sqrt(Re z2 / Re z1) * |z1| / |z1 + z2|
    #       = 2 * sqrt(75 / 50) * sqrt(2600) / sqrt(15725)
    s21_mag = 2 * np.sqrt(75 / 50) * np.sqrt(2600) / np.sqrt(15725)
    # |S12| = 2 * sqrt(Re z1 / Re z2) * |z2| / |z1 + z2|
    #       = 2 * sqrt(50 / 75) * sqrt(6025) / sqrt(15725)
    s12_mag = 2 * np.sqrt(50 / 75) * np.sqrt(6025) / np.sqrt(15725)
    np.testing.assert_allclose(abs(s[0, 1, 0]), s21_mag, rtol=1e-12)
    np.testing.assert_allclose(abs(s[0, 0, 1]), s12_mag, rtol=1e-12)
    # The reference phase cancels in the product:
    # S12 * S21 = 4 * z1 * z2 / (z1 + z2)**2
    #           = 4 * (3950 - 250j) / (125 - 10j)**2
    product = 4 * (3950 - 250j) / (125 - 10j) ** 2
    np.testing.assert_allclose(s[0, 0, 1] * s[0, 1, 0], product, rtol=1e-12)


@pytest.mark.parametrize("s_def", ["power", "pseudo"])
def test_complex_array_matches_pointwise(s_def):
    z1 = np.array([50 + 10j, 30 - 5j])
    z2 = np.array([75 - 20j, 60 + 15j])
    s = np.asarray(impedance_mismatch(z1, z2, s_def=s_def))
    assert s.shape == (2, 2, 2)
    for k in range(2):
        single = _as_stack(impedance_mismatch(z1[k], z2[k], s_def=s_def))
        np.testing.assert_allclose(s[k], single[0], rtol=1e-12)


# NOT SETTLED: 'traveling' is described only as "the initial implementation"; what are its S11, S21, S12 and S22 formulas for complex z1 and z2?
# NOT SETTLED: the pseudo-wave reference voltage phase arg(v0) is not stated, which affects the phase of S21 and S12 for complex impedances; is it zero at both ports?
