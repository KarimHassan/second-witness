import numpy as np
import pytest

from skrf.mathFunctions import db_2_np

# Definition of the units (amplitude ratio A):
#   dB = 20*log10(A), Np = ln(A)  =>  Np = dB * ln(10)/20
# ln(10) = 2.302585092994046, so 1 dB = 0.11512925464970229 Np


@pytest.mark.parametrize(
    "db, expected",
    [
        (1.0, 0.11512925464970229),    # 1 * ln(10)/20 = 2.302585092994046/20
        (20.0, 2.302585092994046),     # 20 * ln(10)/20 = ln(10)
        (-20.0, -2.302585092994046),   # -20 * ln(10)/20 = -ln(10)
        (6.0, 0.6907755278982137),     # 6 * 0.11512925464970229
        (-3.0, -0.34538776394910686),  # -3 * 0.11512925464970229
        (0.5, 0.057564627324851146),   # 0.5 * 0.11512925464970229
        (100.0, 11.512925464970229),   # 100 * 0.11512925464970229
        (0.0, 0.0),                    # 0 * ln(10)/20 = 0
    ],
)
def test_scalar_values(db, expected):
    assert db_2_np(db) == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_one_neper_in_db():
    # 1 Np = 20/ln(10) dB = 20/2.302585092994046 = 8.685889638065037 dB
    assert db_2_np(8.685889638065037) == pytest.approx(1.0, rel=1e-12)


def test_integer_input():
    # 10 * ln(10)/20 = ln(10)/2 = 1.151292546497023
    assert db_2_np(10) == pytest.approx(1.151292546497023, rel=1e-12)


def test_array_input():
    db = np.array([-40.0, 0.0, 20.0, 40.0])
    # [-2*ln(10), 0, ln(10), 2*ln(10)]
    expected = np.array([-4.605170185988092, 0.0, 2.302585092994046, 4.605170185988092])
    result = db_2_np(db)
    assert np.shape(result) == (4,)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-15)


def test_two_dimensional_array_input():
    db = np.array([[1.0, 2.0], [3.0, 4.0]])
    # each element times 0.11512925464970229
    expected = np.array([
        [0.11512925464970229, 0.23025850929940458],
        [0.34538776394910686, 0.46051701859880917],
    ])
    result = db_2_np(db)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_list_input():
    # [20*ln(10)/20, 40*ln(10)/20] = [ln(10), 2*ln(10)]
    result = db_2_np([20.0, 40.0])
    np.testing.assert_allclose(result, [2.302585092994046, 4.605170185988092], rtol=1e-12)


def test_input_array_not_modified():
    db = np.array([1.0, 2.0, 3.0])
    db_2_np(db)
    np.testing.assert_array_equal(db, np.array([1.0, 2.0, 3.0]))
