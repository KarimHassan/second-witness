import numpy as np
import pytest

from skrf.mathFunctions import db_per_100feet_2_db_per_100meter, meter_2_feet

# 1 ft = 0.3048 m, so 1 m = 1 / 0.3048 = 3.280839895 ft.
# 100 m is therefore 3.280839895 times as long as 100 ft.
FEET_PER_METER = 1 / 0.3048
RTOL = 1e-5


def test_default_is_one_db_per_100feet():
    # 1 * 3.280839895 = 3.280839895
    assert db_per_100feet_2_db_per_100meter() == pytest.approx(3.280839895, rel=RTOL)


@pytest.mark.parametrize(
    "value, expected",
    [
        (1, 3.280839895),     # 1 * 3.280839895
        (2.5, 8.202099738),   # 2.5 * 3.280839895
        (10, 32.80839895),    # 10 * 3.280839895
        (0.3048, 1.0),        # 0.3048 / 0.3048
        (30.48, 100.0),       # 30.48 / 0.3048
    ],
)
def test_scalar_values(value, expected):
    assert db_per_100feet_2_db_per_100meter(value) == pytest.approx(expected, rel=RTOL)


def test_keyword_argument():
    # 4 * 3.280839895 = 13.12335958
    result = db_per_100feet_2_db_per_100meter(db_per_100feet=4)
    assert result == pytest.approx(13.12335958, rel=RTOL)


def test_matches_documented_formula():
    # documented: db_per_100meter = db_per_100feet * meter_2_feet()
    value = 7.3
    assert db_per_100feet_2_db_per_100meter(value) == pytest.approx(
        value * meter_2_feet(), rel=1e-12
    )


def test_numpy_array_input():
    values = np.array([0.0, 1.0, 3.0, 12.0])
    # 0 * 3.280839895 = 0
    # 1 * 3.280839895 = 3.280839895
    # 3 * 3.280839895 = 9.842519685
    # 12 * 3.280839895 = 39.37007874
    expected = np.array([0.0, 3.280839895, 9.842519685, 39.37007874])
    result = db_per_100feet_2_db_per_100meter(values)
    assert result.shape == values.shape
    np.testing.assert_allclose(result, expected, rtol=RTOL)


def test_two_dimensional_array_input():
    values = np.array([[1.0, 2.0], [5.0, 20.0]])
    # 1 * 3.280839895 = 3.280839895, 2 * 3.280839895 = 6.56167979
    # 5 * 3.280839895 = 16.40419948, 20 * 3.280839895 = 65.6167979
    expected = np.array([[3.280839895, 6.56167979], [16.40419948, 65.6167979]])
    result = db_per_100feet_2_db_per_100meter(values)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=RTOL)


def test_list_input_is_array_like():
    # 1 * 3.280839895 = 3.280839895, 2 * 3.280839895 = 6.56167979
    result = db_per_100feet_2_db_per_100meter([1.0, 2.0])
    np.testing.assert_allclose(result, [3.280839895, 6.56167979], rtol=RTOL)


def test_input_array_is_not_modified():
    values = np.array([1.0, 2.0])
    db_per_100feet_2_db_per_100meter(values)
    np.testing.assert_array_equal(values, np.array([1.0, 2.0]))


def test_ratio_is_length_ratio():
    # output / input = (100 m) / (100 ft) = 1 / 0.3048 = 3.280839895
    values = np.array([0.5, 6.0, 250.0])
    ratio = db_per_100feet_2_db_per_100meter(values) / values
    np.testing.assert_allclose(ratio, FEET_PER_METER, rtol=RTOL)
