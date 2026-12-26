import numpy as np
import pytest

from gstools.krige.tools import get_drift_functions

# Two sample points with distinct prime coordinates, so that every monomial
# has a distinct pair of values:
# point A = (2, 3, 5), point B = (11, 13, 17)
COORDS = (
    np.array([2.0, 11.0]),  # x
    np.array([3.0, 13.0]),  # y
    np.array([5.0, 17.0]),  # z
)


def _evaluate(functions, dim):
    """Evaluate each drift function as f(x, [y, [z]]) at points A and B."""
    pos = COORDS[:dim]
    return [
        tuple(np.broadcast_to(f(*pos), (2,)).astype(float).tolist())
        for f in functions
    ]


def _assert_terms(dim, drift_type, expected):
    """
    Compare the drift terms independently of their order.

    A constant term is tolerated (at most once), since the documentation does
    not say whether it is part of the list.
    """
    values = _evaluate(get_drift_functions(dim, drift_type), dim)
    constant = (1.0, 1.0)
    assert values.count(constant) <= 1
    terms = sorted(v for v in values if v != constant)
    assert terms == sorted(expected)


LINEAR = {
    1: [
        (2, 11),  # x: A = 2, B = 11
    ],
    2: [
        (2, 11),  # x: A = 2, B = 11
        (3, 13),  # y: A = 3, B = 13
    ],
    3: [
        (2, 11),  # x: A = 2, B = 11
        (3, 13),  # y: A = 3, B = 13
        (5, 17),  # z: A = 5, B = 17
    ],
}

QUADRATIC = {
    1: [
        (2, 11),  # x
        (4, 121),  # x^2: 2*2 = 4, 11*11 = 121
    ],
    2: [
        (2, 11),  # x
        (3, 13),  # y
        (4, 121),  # x^2: 2*2 = 4, 11*11 = 121
        (6, 143),  # x*y: 2*3 = 6, 11*13 = 143
        (9, 169),  # y^2: 3*3 = 9, 13*13 = 169
    ],
    3: [
        (2, 11),  # x
        (3, 13),  # y
        (5, 17),  # z
        (4, 121),  # x^2: 2*2 = 4, 11*11 = 121
        (6, 143),  # x*y: 2*3 = 6, 11*13 = 143
        (10, 187),  # x*z: 2*5 = 10, 11*17 = 187
        (9, 169),  # y^2: 3*3 = 9, 13*13 = 169
        (15, 221),  # y*z: 3*5 = 15, 13*17 = 221
        (25, 289),  # z^2: 5*5 = 25, 17*17 = 289
    ],
}


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("drift_type", ["linear", "quadratic", 1, 2])
def test_returns_list_of_callables(dim, drift_type):
    functions = get_drift_functions(dim, drift_type)
    assert isinstance(functions, list)
    assert len(functions) > 0
    assert all(callable(f) for f in functions)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("drift_type", ["linear", 1])
def test_linear_drift_terms(dim, drift_type):
    _assert_terms(dim, drift_type, LINEAR[dim])


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("drift_type", ["quadratic", 2])
def test_quadratic_drift_terms(dim, drift_type):
    _assert_terms(dim, drift_type, QUADRATIC[dim])


def test_cubic_drift_terms_1d():
    expected = [
        (2, 11),  # x
        (4, 121),  # x^2: 2^2 = 4, 11^2 = 121
        (8, 1331),  # x^3: 2^3 = 8, 11^3 = 1331
    ]
    _assert_terms(1, 3, expected)


def test_cubic_drift_terms_2d():
    expected = [
        (2, 11),  # x
        (3, 13),  # y
        (4, 121),  # x^2: 2*2 = 4, 11*11 = 121
        (6, 143),  # x*y: 2*3 = 6, 11*13 = 143
        (9, 169),  # y^2: 3*3 = 9, 13*13 = 169
        (8, 1331),  # x^3: 4*2 = 8, 121*11 = 1331
        (12, 1573),  # x^2*y: 4*3 = 12, 121*13 = 1573
        (18, 1859),  # x*y^2: 2*9 = 18, 11*169 = 1859
        (27, 2197),  # y^3: 9*3 = 27, 169*13 = 2197
    ]
    _assert_terms(2, 3, expected)


# NOT SETTLED: The call signature of the returned callables is not stated (these tests assume f(x, y, z) with one array per coordinate); should they instead take a single position array?
# NOT SETTLED: It is not stated whether the list includes the constant term or in what order the terms appear (the tests accept either); what should the list contain exactly, and in which order?
