import numpy as np
import pytest

from skrf.mathFunctions import np_2_db

# 1 Np is an amplitude ratio of e, so in dB it is 20*log10(e) = 20/ln(10)
DB_PER_NP = 8.685889638065037  # 20 / 2.302585092994046


@pytest.mark.parametrize(
    "nepers, expected_db",
    [
        (1.0, 8.685889638065037),  # 1 * 8.685889638065037
        (2.0, 17.371779276130074),  # 2 * 8.685889638065037
        (0.5, 4.3429448190325185),  # 0.5 * 8.685889638065037
        (10.0, 86.85889638065037),  # 10 * 8.685889638065037
        (-1.0, -8.685889638065037),  # -1 * 8.685889638065037
        (-3.5, -30.40061373322763),  # -3.5 * 8.685889638065037
        (0.0, 0.0),  # 0 * 8.685889638065037
        (2.302585092994046, 20.0),  # ln(10): 20*log10(10) = 20
        (0.6931471805599453, 6.020599913279624),  # ln(2): 20*log10(2)
        (0.11512925464970228, 1.0),  # ln(10)/20: (ln(10)/20) * (20/ln(10)) = 1
    ],
)
def test_scalar_values(nepers, expected_db):
    assert np_2_db(nepers) == pytest.approx(expected_db, rel=1e-12, abs=1e-12)


def test_integer_input():
    # 3 * 8.685889638065037 = 26.05766891419511
    assert np_2_db(3) == pytest.approx(26.05766891419511, rel=1e-12)


def test_scalar_input_gives_scalar_output():
    assert np.ndim(np_2_db(1.0)) == 0


def test_array_input():
    x = np.array([-2.0, 0.0, 1.0, 4.0])
    # each element * 8.685889638065037
    expected = np.array(
        [
            -17.371779276130074,  # -2 * 8.685889638065037
            0.0,  # 0 * 8.685889638065037
            8.685889638065037,  # 1 * 8.685889638065037
            34.74355855226015,  # 4 * 8.685889638065037
        ]
    )
    result = np_2_db(x)
    assert result.shape == x.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("sequence_type", [list, tuple])
def test_sequence_input(sequence_type):
    result = np_2_db(sequence_type([1.0, 2.0]))
    # [1 * 8.685889638065037, 2 * 8.685889638065037]
    expected = [8.685889638065037, 17.371779276130074]
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_two_dimensional_array():
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = np_2_db(x)
    assert result.shape == (2, 2)
    # x * DB_PER_NP, elementwise
    np.testing.assert_allclose(result, x * DB_PER_NP, rtol=1e-12)


def test_input_array_is_not_modified():
    x = np.array([1.0, 2.0])
    np_2_db(x)
    np.testing.assert_array_equal(x, np.array([1.0, 2.0]))


# LOOKS WRONG: the Parameters section names the argument `np`, but the signature names it `x`; the documentation should say `x`, otherwise a caller following it with `np=` would get a TypeError.
