import warnings

import numpy as np
import pytest

from control.xferfcn import TransferFunction


def check(got, expected):
    expected = np.asarray(expected, dtype=complex)
    got = np.asarray(got)
    assert got.size == expected.size
    np.testing.assert_allclose(
        got.reshape(expected.shape), expected, rtol=1e-6, atol=0
    )


def test_real_point():
    sys = TransferFunction([1, 2], [1, 3, 5])
    # (2 + 2) / (4 + 6 + 5) = 4/15
    check(sys.horner(2.0), 4 / 15)


def test_complex_point():
    sys = TransferFunction([2, 3], [1, 4, 5])
    # num: 2(1+1j) + 3 = 5+2j
    # den: (1+1j)^2 + 4(1+1j) + 5 = 2j + 4+4j + 5 = 9+6j
    # (5+2j)(9-6j) / (81+36) = (57-12j)/117
    check(sys.horner(1 + 1j), (57 - 12j) / 117)


def test_imaginary_axis():
    sys = TransferFunction([1, 1], [1, 2, 1])
    # (s+1)/(s+1)^2 = 1/(1+2j) = (1-2j)/5
    check(sys.horner(2j), 0.2 - 0.4j)


def test_result_is_complex_for_real_input():
    sys = TransferFunction([1], [1, 1])
    assert np.iscomplexobj(sys.horner(1.0))


def test_zero_of_transfer_function():
    sys = TransferFunction([1, -2], [1, 1])
    # (2 - 2) / (2 + 1) = 0
    check(sys.horner(2.0), 0)


def test_discrete_time():
    sys = TransferFunction([1], [1, -0.5], 0.1)
    # 1/(1j - 0.5) = (-0.5 - 1j)/1.25 = -0.4 - 0.8j
    check(sys.horner(1j), -0.4 - 0.8j)


def test_array_of_points():
    sys = TransferFunction([1], [1, 1])
    x = np.array([0, 1, 1j])
    # 1/(0+1) = 1; 1/(1+1) = 0.5; 1/(1+1j) = 0.5-0.5j
    check(sys.horner(x), [1, 0.5, 0.5 - 0.5j])


def test_mimo_each_channel():
    num = [[[1], [2]], [[3, 0], [1, 1]]]
    den = [[[1, 1], [1, 2]], [[1, 3], [1]]]
    sys = TransferFunction(num, den)
    # at s=1: 1/(1+1), 2/(1+2); 3*1/(1+3), (1+1)/1
    check(sys.horner(1.0), [[1 / 2, 2 / 3], [3 / 4, 2]])


def test_very_small_result_from_large_frequency():
    sys = TransferFunction([1], [1, 1])
    # 1/(1 + 1e12j) = (1 - 1e12j)/(1 + 1e24)
    check(sys.horner(1e12j), (1 - 1e12j) / (1 + 1e24))


def test_very_large_result_from_small_frequency():
    sys = TransferFunction([1], [1, 0])
    # 1/(1e-12j) = -1e12j
    check(sys.horner(1e-12j), -1e12j)


def test_very_small_numerator_coefficient():
    sys = TransferFunction([1e-12], [1, 1])
    # 1e-12/(1+1) = 5e-13
    check(sys.horner(1.0), 5e-13)


def test_very_large_numerator_coefficient():
    sys = TransferFunction([1e12], [1, 1])
    # 1e12/(1+1) = 5e11
    check(sys.horner(1.0), 5e11)


def test_very_small_result_from_polynomial():
    sys = TransferFunction([1, 0, 0], [1])
    # (1e-6)^2 = 1e-12
    check(sys.horner(1e-6), 1e-12)


def test_very_large_result_from_polynomial():
    sys = TransferFunction([1, 0, 0], [1])
    # (1e6)^2 = 1e12
    check(sys.horner(1e6), 1e12)


@pytest.mark.parametrize("w", [1e-12, 1e12])
def test_frequency_unit_scaling(w):
    sys = TransferFunction([w], [1, w])
    # w/(jw + w) = 1/(1+1j) = 0.5-0.5j
    check(sys.horner(1j * w), 0.5 - 0.5j)


def test_second_call_with_new_point():
    sys = TransferFunction([1], [1, 1])
    # 1/(1+1) = 0.5
    check(sys.horner(1.0), 0.5)
    # 1/(3+1) = 0.25
    check(sys.horner(3.0), 0.25)


def test_second_call_after_changing_input_array_in_place():
    sys = TransferFunction([1], [1, 1])
    x = np.array([1.0 + 0j, 3.0 + 0j])
    # 1/2, 1/4
    check(sys.horner(x), [0.5, 0.25])
    x[0] = 4.0
    # 1/(4+1) = 0.2, 1/4
    check(sys.horner(x), [0.2, 0.25])


def test_pole_warns_by_default():
    sys = TransferFunction([1], [1, -1])
    with pytest.warns(Warning):
        sys.horner(1.0)


def test_pole_warning_can_be_turned_off_on_second_call():
    sys = TransferFunction([1], [1, -1])
    with pytest.warns(Warning):
        sys.horner(1.0, warn_infinite=True)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        sys.horner(1.0, warn_infinite=False)
    assert len(record) == 0


def test_no_warning_away_from_pole():
    sys = TransferFunction([1], [1, -1])
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got = sys.horner(3.0)
    assert len(record) == 0
    # 1/(3-1) = 0.5
    check(got, 0.5)


# LOOKS WRONG: the return type is stated as "complex", I would expect an array of complex values where needed, because a MIMO system has one value for each input/output pair.

# NOT SETTLED: the shape of the returned value is not given; for scalar or array x, is it (noutputs, ninputs, len(x)), or are length-one dimensions dropped?
