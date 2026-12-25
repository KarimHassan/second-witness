import numpy as np
import pytest

from skrf.mathFunctions import dbdeg_2_reim

ATOL = 1e-12


@pytest.mark.parametrize(
    "deg, expected",
    [
        (0.0, 1 + 0j),  # 0 dB -> magnitude 1; cos0 + j sin0 = 1
        (90.0, 0 + 1j),  # cos90 + j sin90 = j
        (180.0, -1 + 0j),  # cos180 + j sin180 = -1
        (-90.0, 0 - 1j),  # cos(-90) + j sin(-90) = -j
        (45.0, np.sqrt(0.5) + 1j * np.sqrt(0.5)),  # cos45 = sin45 = sqrt(1/2)
        (60.0, 0.5 + 1j * np.sqrt(3) / 2),  # cos60 = 1/2, sin60 = sqrt(3)/2
        (450.0, 0 + 1j),  # 450 - 360 = 90 -> j
    ],
)
def test_zero_db_gives_unit_phasor(deg, expected):
    z = dbdeg_2_reim(0.0, deg)
    np.testing.assert_allclose(z, expected, rtol=0, atol=ATOL)


def test_array_inputs_are_converted_elementwise():
    db = np.array([0.0, 0.0, 0.0, 0.0])
    deg = np.array([0.0, 90.0, 180.0, 270.0])
    z = dbdeg_2_reim(db, deg)
    # magnitude 1 at quarter turns: 1, j, -1, -j
    expected = np.array([1, 1j, -1, -1j])
    assert np.shape(z) == (4,)
    np.testing.assert_allclose(z, expected, rtol=0, atol=ATOL)


def test_two_dimensional_shape_is_preserved():
    db = np.zeros((2, 2))
    deg = np.array([[0.0, 90.0], [180.0, -90.0]])
    z = dbdeg_2_reim(db, deg)
    # magnitude 1 at each angle: [[1, j], [-1, -j]]
    expected = np.array([[1, 1j], [-1, -1j]])
    assert np.shape(z) == (2, 2)
    np.testing.assert_allclose(z, expected, rtol=0, atol=ATOL)


def test_result_is_complex_even_for_zero_phase():
    z = dbdeg_2_reim(np.array([0.0]), np.array([0.0]))
    assert np.iscomplexobj(z)


@pytest.mark.parametrize("db", [-40.0, -3.0, 6.0, 20.0])
def test_phase_of_result_equals_input_degrees(db):
    deg = np.array([-135.0, -30.0, 0.0, 30.0, 135.0])
    z = dbdeg_2_reim(np.full(deg.shape, db), deg)
    # all angles lie within (-180, 180), so the argument is the input itself
    np.testing.assert_allclose(np.angle(z, deg=True), deg, rtol=0, atol=1e-10)


def test_magnitude_does_not_depend_on_phase():
    deg = np.array([0.0, 17.0, 90.0, 200.0, -75.0])
    z = dbdeg_2_reim(np.full(deg.shape, 7.0), deg)
    # one dB value -> one magnitude, equal to that at 0 deg
    reference = np.abs(dbdeg_2_reim(7.0, 0.0))
    np.testing.assert_allclose(np.abs(z), reference, rtol=1e-12)


def test_magnitude_relative_to_unity_follows_sign_of_db():
    z = dbdeg_2_reim(np.array([-10.0, 0.0, 10.0]), np.zeros(3))
    mag = np.abs(z)
    assert mag[0] < 1.0  # negative dB -> ratio below 1
    assert mag[1] == pytest.approx(1.0)  # log(1) = 0 dB
    assert mag[2] > 1.0  # positive dB -> ratio above 1


def test_adding_db_multiplies_magnitudes():
    a, b = 4.0, 9.0
    combined = np.abs(dbdeg_2_reim(a + b, 0.0))
    product = np.abs(dbdeg_2_reim(a, 0.0)) * np.abs(dbdeg_2_reim(b, 0.0))
    # logarithmic scale: |z(4 + 9)| = |z(4)| * |z(9)|
    assert combined == pytest.approx(product, rel=1e-12)


# NOT SETTLED: the dB formula is not given; is magnitude 10**(db/20) (amplitude ratio) or 10**(db/10) (power ratio)?
