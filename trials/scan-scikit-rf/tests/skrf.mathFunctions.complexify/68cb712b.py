import numpy as np
import pytest

from skrf.mathFunctions import complexify


def square(x):
    return x**2


def plus_one(x):
    return x + 1


def test_returns_callable():
    assert callable(complexify(square))


def test_docstring_example():
    f_c = complexify(lambda x: x)
    z = 0.2 - 1j * 0.3
    # f(0.2) + 1j*f(-0.3) = 0.2 - 0.3j
    assert f_c(z) == pytest.approx(0.2 - 0.3j)


def test_nonlinear_function_applied_to_each_part():
    f_c = complexify(square)
    # f(3) + 1j*f(4) = 9 + 16j (not (3+4j)**2 = -7+24j)
    assert f_c(3 + 4j) == pytest.approx(9 + 16j)


def test_negative_parts():
    f_c = complexify(square)
    # f(-2) + 1j*f(-5) = 4 + 25j
    assert f_c(-2 - 5j) == pytest.approx(4 + 25j)


def test_real_input_still_evaluates_imaginary_part():
    f_c = complexify(plus_one)
    # f(2) + 1j*f(0) = 3 + 1j
    assert f_c(2.0) == pytest.approx(3 + 1j)


def test_purely_imaginary_input():
    f_c = complexify(plus_one)
    # f(0) + 1j*f(2) = 1 + 3j
    assert f_c(2j) == pytest.approx(1 + 3j)


def test_array_input():
    f_c = complexify(square)
    z = np.array([1 + 2j, -3 + 0.5j])
    # [1**2 + 1j*2**2, (-3)**2 + 1j*0.5**2] = [1+4j, 9+0.25j]
    expected = np.array([1 + 4j, 9 + 0.25j])
    np.testing.assert_allclose(f_c(z), expected)


def test_f_receives_only_real_values():
    received = []

    def record(x):
        received.append(x)
        return x

    complexify(record)(1.5 - 2.5j)

    assert all(np.isrealobj(x) for x in received)
    # real(z) = 1.5 and imag(z) = -2.5; call order is not specified
    assert sorted(float(x) for x in received) == [-2.5, 1.5]


def test_named_argument_that_is_not_first():
    def f(a, x):
        return a * x**2

    f_c = complexify(f, name="x")
    z = 2 + 3j

    # The documentation does not say how z is passed to f_c when name is
    # given, so accept either positionally or under the given name.
    try:
        result = f_c(z, a=10)
    except (TypeError, KeyError):
        result = f_c(a=10, x=z)

    # f(10, 2) + 1j*f(10, 3) = 10*4 + 1j*10*9 = 40 + 90j
    assert result == pytest.approx(40 + 90j)


# NOT SETTLED: how the complex value and the other arguments are passed to f_c when name is given; should callers pass z positionally or as the keyword called name?
