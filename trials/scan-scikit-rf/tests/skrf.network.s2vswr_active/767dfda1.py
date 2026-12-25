import numpy as np
import pytest

from skrf.network import s2s_active, s2vswr_active


def _diagonal_s():
    s = np.zeros((2, 3, 3), dtype=complex)
    s[0] = np.diag([0.5, 0.2j, -0.6])
    s[1] = np.diag([0.3 + 0.4j, 0.0, -0.8j])
    return s


# With no coupling between ports, the reflection seen at port m is S_mm.
_DIAGONAL_EXPECTED = np.array([
    [
        3.0,  # (1 + 0.5) / (1 - 0.5) = 1.5 / 0.5
        1.5,  # |0.2j| = 0.2; 1.2 / 0.8
        4.0,  # |-0.6| = 0.6; 1.6 / 0.4
    ],
    [
        3.0,  # |0.3 + 0.4j| = 0.5; 1.5 / 0.5
        1.0,  # (1 + 0) / (1 - 0)
        9.0,  # |-0.8j| = 0.8; 1.8 / 0.2
    ],
])


@pytest.mark.parametrize("a", [
    np.array([1, 1, 1], dtype=complex),
    np.array([1, 2j, -0.5], dtype=complex),
    np.array([0.1 + 0.3j, 4.0, 2 - 1j]),
])
def test_uncoupled_ports_give_vswr_of_each_reflection(a):
    result = s2vswr_active(_diagonal_s(), a)
    np.testing.assert_allclose(result, _DIAGONAL_EXPECTED, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("gamma, expected", [
    (0.0 + 0.0j, 1.0),   # (1 + 0) / (1 - 0)
    (0.5 + 0.0j, 3.0),   # 1.5 / 0.5
    (-0.5 + 0.0j, 3.0),  # magnitude 0.5; 1.5 / 0.5
    (0.6j, 4.0),         # magnitude 0.6; 1.6 / 0.4
    (0.54 - 0.72j, 19.0),  # magnitude 0.9; 1.9 / 0.1
])
def test_one_port(gamma, expected):
    s = np.array([[[gamma]]], dtype=complex)
    a = np.array([2.0 - 3.0j])
    result = s2vswr_active(s, a)
    np.testing.assert_allclose(result, [[expected]], rtol=1e-12)


@pytest.mark.parametrize("nfreqs, nports", [(1, 1), (1, 4), (5, 2), (4, 3)])
def test_output_shape_is_nfreqs_by_nports(nfreqs, nports):
    s = np.zeros((nfreqs, nports, nports), dtype=complex)
    a = np.ones(nports, dtype=complex)
    result = s2vswr_active(s, a)
    assert result.shape == (nfreqs, nports)
    # every active S is 0, so VSWR = (1 + 0) / (1 - 0) = 1
    np.testing.assert_allclose(result, np.ones((nfreqs, nports)), rtol=1e-12)


def test_coupled_ports_follow_vswr_formula_of_active_s():
    rng = np.random.default_rng(1234)
    shape = (6, 3, 3)
    s = rng.uniform(-1, 1, shape) + 1j * rng.uniform(-1, 1, shape)
    s *= 0.1  # keep the coupled reflections small
    a = np.array([1.0, 0.8 * np.exp(0.7j), 1.2 * np.exp(-2.1j)])

    # The documentation defines the result from the active S-parameters,
    # which are provided by s2s_active: (1 + |S_act|) / (1 - |S_act|)
    magnitude = np.abs(s2s_active(s, a))
    expected = (1 + magnitude) / (1 - magnitude)

    result = s2vswr_active(s, a)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_result_has_no_imaginary_part():
    a = np.array([1, 1j, -1], dtype=complex)
    result = s2vswr_active(_diagonal_s(), a)
    # a ratio of real magnitudes is real
    np.testing.assert_allclose(np.imag(result), 0.0, atol=1e-12)


def test_inputs_are_not_modified():
    s = _diagonal_s()
    a = np.array([1, 2j, -0.5], dtype=complex)
    s_original, a_original = s.copy(), a.copy()
    s2vswr_active(s, a)
    np.testing.assert_array_equal(s, s_original)
    np.testing.assert_array_equal(a, a_original)


# LOOKS WRONG: the return value is documented as a "complex array", I would expect a real array, because VSWR is computed only from magnitudes.
# LOOKS WRONG: the VSWR formula is given without restriction, I would expect a condition |active(s)_m| < 1, because an active reflection can exceed 1 through coupling and the formula then gives a negative VSWR.
# NOT SETTLED: the documentation gives no formula for the active S-parameter; is it sum_n(S_mn * a_n) / a_m, or does it use another convention (for example conjugated excitations)?
