import numpy as np
import pytest

from skrf.mathFunctions import complex_2_quadrature


@pytest.mark.parametrize(
    "z, expected_mag, expected_arc",
    [
        # |1| = 1; arg = 0; arc = 1*0 = 0
        (1 + 0j, 1.0, 0.0),
        # |5| = 5; arg = 0; arc = 5*0 = 0
        (5 + 0j, 5.0, 0.0),
        # |1j| = 1; arg = pi/2; arc = 1*pi/2
        (1j, 1.0, np.pi / 2),
        # |3j| = 3; arg = pi/2; arc = 3*pi/2
        (3j, 3.0, 3 * np.pi / 2),
        # |-2j| = 2; arg = -pi/2; arc = 2*(-pi/2) = -pi
        (-2j, 2.0, -np.pi),
        # |1+1j| = sqrt(2); arg = pi/4; arc = sqrt(2)*pi/4
        (1 + 1j, np.sqrt(2), np.sqrt(2) * np.pi / 4),
        # |-1+1j| = sqrt(2); arg = 3*pi/4; arc = sqrt(2)*3*pi/4
        (-1 + 1j, np.sqrt(2), np.sqrt(2) * 3 * np.pi / 4),
        # |-1-1j| = sqrt(2); arg = -3*pi/4; arc = -sqrt(2)*3*pi/4
        (-1 - 1j, np.sqrt(2), -np.sqrt(2) * 3 * np.pi / 4),
        # |1-1j| = sqrt(2); arg = -pi/4; arc = -sqrt(2)*pi/4
        (1 - 1j, np.sqrt(2), -np.sqrt(2) * np.pi / 4),
        # |3+4j| = sqrt(9+16) = 5; arg = atan2(4, 3); arc = 5*atan2(4, 3)
        (3 + 4j, 5.0, 5 * np.arctan2(4, 3)),
    ],
)
def test_scalar_values(z, expected_mag, expected_arc):
    mag, arc = complex_2_quadrature(z)
    assert mag == pytest.approx(expected_mag)
    assert arc == pytest.approx(expected_arc)


def test_returns_two_outputs():
    result = complex_2_quadrature(1 + 1j)
    assert len(result) == 2


def test_array_input():
    z = np.array([2 + 0j, 2j, -3j, 3 + 4j])
    mag, arc = complex_2_quadrature(z)
    # magnitudes: 2, 2, 3, sqrt(9+16) = 5
    np.testing.assert_allclose(mag, [2.0, 2.0, 3.0, 5.0])
    # arcs: 2*0, 2*pi/2, 3*(-pi/2), 5*atan2(4, 3)
    np.testing.assert_allclose(
        arc, [0.0, np.pi, -3 * np.pi / 2, 5 * np.arctan2(4, 3)]
    )


def test_two_dimensional_array_keeps_shape():
    z = np.array([[1j, 2 + 0j], [-4j, 1 + 1j]])
    mag, arc = complex_2_quadrature(z)
    assert np.shape(mag) == (2, 2)
    assert np.shape(arc) == (2, 2)
    # magnitudes: 1, 2; 4, sqrt(2)
    np.testing.assert_allclose(mag, [[1.0, 2.0], [4.0, np.sqrt(2)]])
    # arcs: 1*pi/2, 2*0; 4*(-pi/2), sqrt(2)*pi/4
    np.testing.assert_allclose(
        arc, [[np.pi / 2, 0.0], [-2 * np.pi, np.sqrt(2) * np.pi / 4]]
    )


def test_list_input():
    mag, arc = complex_2_quadrature([1j, 2j])
    # magnitudes: 1, 2
    np.testing.assert_allclose(mag, [1.0, 2.0])
    # arcs: 1*pi/2, 2*pi/2
    np.testing.assert_allclose(arc, [np.pi / 2, np.pi])


def test_conjugate_negates_arc_length():
    mag, arc = complex_2_quadrature(2 + 5j)
    mag_conj, arc_conj = complex_2_quadrature(2 - 5j)
    # |2+5j| = |2-5j| = sqrt(29); arg(conj z) = -arg(z)
    assert mag == pytest.approx(np.sqrt(29))
    assert mag_conj == pytest.approx(np.sqrt(29))
    assert arc == pytest.approx(np.sqrt(29) * np.arctan2(5, 2))
    assert arc_conj == pytest.approx(-np.sqrt(29) * np.arctan2(5, 2))


# LOOKS WRONG: the docstring with `\arg` is shown without an r prefix, I would expect r""" or `\\arg`, because Python reads `\a` as a bell character and corrupts the formula.
