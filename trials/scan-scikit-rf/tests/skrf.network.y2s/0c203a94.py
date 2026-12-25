import numpy as np
import pytest

from skrf.network import y2s


def _y(matrix):
    """Make a single-frequency admittance array of shape (1, n, n)."""
    return np.array([matrix], dtype=complex)


@pytest.mark.parametrize("s_def", ["power", "pseudo"])
@pytest.mark.parametrize(
    "y, expected",
    [
        # Z = 50:  (50-50)/(50+50) = 0
        (1 / 50, 0.0),
        # Z = 100: (100-50)/(100+50) = 1/3
        (1 / 100, 1 / 3),
        # Z = 25:  (25-50)/(25+50) = -1/3
        (1 / 25, -1 / 3),
        # Z = 50j: (50j-50)/(50j+50) = j
        (1 / 50j, 1j),
    ],
)
def test_one_port_real_reference(s_def, y, expected):
    s = y2s(_y([[y]]), z0=50, s_def=s_def)
    np.testing.assert_allclose(s, _y([[expected]]), atol=1e-12)


def test_default_reference_impedance_is_50_ohm():
    # y = 1/150: (1 - 50/150)/(1 + 50/150) = (2/3)/(4/3) = 0.5
    s = y2s(_y([[1 / 150]]))
    np.testing.assert_allclose(s, _y([[0.5]]), atol=1e-12)


def test_open_circuit_two_port_gives_identity():
    # Y = 0: F (1)(1)^-1 F^-1 = identity
    s = y2s(np.zeros((1, 2, 2), dtype=complex), z0=50)
    np.testing.assert_allclose(s, _y([[1, 0], [0, 1]]), atol=1e-12)


def test_series_element_unequal_real_port_impedances():
    # Series Zs = 50 between ports, z01 = 50, z02 = 100, D = Zs+z01+z02 = 200
    y = _y([[0.02, -0.02], [-0.02, 0.02]])
    # S11 = (50+100-50)/200 = 0.5
    # S22 = (50+50-100)/200 = 0
    # S21 = S12 = 2*sqrt(50*100)/200 = sqrt(2)/2
    r = np.sqrt(2) / 2
    s = y2s(y, z0=np.array([50, 100]), s_def="power")
    np.testing.assert_allclose(s, _y([[0.5, r], [r, 0]]), atol=1e-12)


def test_each_frequency_is_converted_independently():
    y = np.array([[[1 / 50]], [[1 / 100]], [[1 / 25]]], dtype=complex)
    # (50-50)/100 = 0; (100-50)/150 = 1/3; (25-50)/75 = -1/3
    expected = np.array([[[0]], [[1 / 3]], [[-1 / 3]]], dtype=complex)
    s = y2s(y, z0=50)
    assert s.shape == (3, 1, 1)
    np.testing.assert_allclose(s, expected, atol=1e-12)


def test_power_waves_complex_reference():
    # Z = 50, z0 = 50+50j
    # (Z - conj(z0))/(Z + z0) = 50j/(100+50j) = j/(2+j) = 0.2+0.4j
    s = y2s(_y([[0.02]]), z0=50 + 50j, s_def="power")
    np.testing.assert_allclose(s, _y([[0.2 + 0.4j]]), atol=1e-12)


def test_power_waves_conjugate_match_has_no_reflection():
    # Z = conj(z0) = 50-50j, so the numerator Z - conj(z0) = 0
    s = y2s(_y([[1 / (50 - 50j)]]), z0=50 + 50j, s_def="power")
    np.testing.assert_allclose(s, _y([[0]]), atol=1e-12)


def test_pseudo_waves_complex_reference():
    # Z = 50, z0 = 50+50j
    # (Z - z0)/(Z + z0) = -50j/(100+50j) = -0.2-0.4j
    s = y2s(_y([[0.02]]), z0=50 + 50j, s_def="pseudo")
    np.testing.assert_allclose(s, _y([[-0.2 - 0.4j]]), atol=1e-12)


def test_pseudo_waves_two_port_unequal_complex_references():
    # Z = [[100, 50], [50, 100]], so Y = [[100, -50], [-50, 100]]/7500
    y = _y([[100 / 7500, -50 / 7500], [-50 / 7500, 100 / 7500]])
    z0 = np.array([50, 50 + 50j])
    # Z-G = [[50, 50], [50, 50-50j]]
    # Z+G = [[150, 50], [50, 150+50j]], det = 150*(150+50j)-2500 = 20000+7500j
    det = 20000 + 7500j
    # (Z-G)(Z+G)^-1 = [[5000+2500j, 5000], [5000+5000j, 5000-7500j]]/det
    # U1 = sqrt(50)/50, U2 = sqrt(50)/|50+50j| = 1/10, so U1/U2 = sqrt(2)
    expected = _y(
        [
            [(5000 + 2500j) / det, np.sqrt(2) * 5000 / det],
            [(5000 + 5000j) / det / np.sqrt(2), (5000 - 7500j) / det],
        ]
    )
    s = y2s(y, z0=z0, s_def="pseudo")
    np.testing.assert_allclose(s, expected, atol=1e-12)


def test_default_definition_is_power():
    # Power: (50 - (50-50j))/(100+50j) = 0.2+0.4j (pseudo would be -0.2-0.4j)
    s = y2s(_y([[0.02]]), z0=50 + 50j)
    np.testing.assert_allclose(s, _y([[0.2 + 0.4j]]), atol=1e-12)


def test_real_dtype_admittance_keeps_imaginary_part():
    # Same case as above with a float input: S = 0.2+0.4j
    y = np.array([[[0.02]]], dtype=float)
    s = y2s(y, z0=50 + 50j, s_def="power")
    np.testing.assert_allclose(s, _y([[0.2 + 0.4j]]), atol=1e-12)


def test_input_is_not_modified():
    y = _y([[0.02, -0.01], [-0.01, 0.03]])
    original = y.copy()
    y2s(y, z0=50)
    np.testing.assert_array_equal(y, original)


# LOOKS WRONG: the power-wave formula is S = F (1 - G Y)(1 + G Y)^-1 F^-1, but I expect S = F (1 - G* Y)(1 + G Y)^-1 F^-1, because Kurokawa conjugates the reference impedance in the numerator; the two differ for complex z0, and these tests follow Kurokawa.
# LOOKS WRONG: the signature says the return type is Network, but the Returns section says complex array-like; I expect an array annotation, and these tests assume an array is returned.
# NOT SETTLED: 'traveling' is defined only as "the initial implementation" with no formula, so its values are untested; what equation should it follow, especially for complex z0?
