import pytest
from sympy import symbols
from sympy.polys.domains import ZZ, QQ
from sympy.polys.domains.polynomialring import PolynomialRing

x, y, z = symbols("x y z")


def convert(K1, K0, expr):
    return K1.from_FractionField(K0.from_sympy(expr), K0)


def check(K1, result, expected):
    assert K1.of_type(result)
    assert K1.to_dict(result) == expected


@pytest.mark.parametrize("domain", [ZZ, QQ])
def test_polynomial_with_unit_denominator(domain):
    K1 = PolynomialRing(domain, (x, y))
    K0 = K1.get_field()
    result = convert(K1, K0, 3*x**2*y - 5*y + 7)
    # 3*x^2*y - 5*y + 7
    check(K1, result, {(2, 1): domain(3), (0, 1): domain(-5), (0, 0): domain(7)})


@pytest.mark.parametrize("domain", [ZZ, QQ])
def test_common_factor_cancels_to_polynomial(domain):
    K1 = PolynomialRing(domain, (x,))
    K0 = K1.get_field()
    a = K0.from_sympy(x**2 - 1) / K0.from_sympy(x - 1)
    result = K1.from_FractionField(a, K0)
    # (x^2 - 1)/(x - 1) = x + 1
    check(K1, result, {(1,): domain(1), (0,): domain(1)})


def test_multivariate_cancellation():
    K1 = PolynomialRing(QQ, (x, y))
    K0 = K1.get_field()
    a = K0.from_sympy(x**2 - y**2) / K0.from_sympy(x + y)
    result = K1.from_FractionField(a, K0)
    # (x^2 - y^2)/(x + y) = x - y
    check(K1, result, {(1, 0): QQ(1), (0, 1): QQ(-1)})


def test_constant_denominator_over_QQ():
    K1 = PolynomialRing(QQ, (x,))
    K0 = K1.get_field()
    a = K0.from_sympy(3*x + 1) / K0.from_sympy(6)
    result = K1.from_FractionField(a, K0)
    # (3x + 1)/6 = (3/6)x + 1/6 = (1/2)x + 1/6
    check(K1, result, {(1,): QQ(1, 2), (0,): QQ(1, 6)})


def test_negative_constant_denominator():
    K1 = PolynomialRing(QQ, (x,))
    K0 = K1.get_field()
    a = K0.from_sympy(x - 4) / K0.from_sympy(-2)
    result = K1.from_FractionField(a, K0)
    # (x - 4)/(-2) = -(1/2)x + 2
    check(K1, result, {(1,): QQ(-1, 2), (0,): QQ(2)})


def test_integer_fraction_field_into_rational_ring():
    K1 = PolynomialRing(QQ, (x,))
    K0 = PolynomialRing(ZZ, (x,)).get_field()
    a = K0.from_sympy(2*x + 3) / K0.from_sympy(4)
    result = K1.from_FractionField(a, K0)
    # (2x + 3)/4 = (1/2)x + 3/4
    check(K1, result, {(1,): QQ(1, 2), (0,): QQ(3, 4)})


def test_rational_fraction_field_into_integer_ring():
    K1 = PolynomialRing(ZZ, (x,))
    K0 = PolynomialRing(QQ, (x,)).get_field()
    result = convert(K1, K0, 4*x - 9)
    # integer coefficients: 4x - 9
    check(K1, result, {(1,): ZZ(4), (0,): ZZ(-9)})


def test_generators_matched_by_symbol_not_position():
    K1 = PolynomialRing(QQ, (x, y))
    K0 = PolynomialRing(QQ, (y, x)).get_field()
    result = convert(K1, K0, x**2 + 3*y)
    # exponents are (x, y): x^2 -> (2, 0), 3y -> (0, 1)
    check(K1, result, {(2, 0): QQ(1), (0, 1): QQ(3)})


def test_into_ring_with_more_generators():
    K1 = PolynomialRing(QQ, (x, y, z))
    K0 = PolynomialRing(QQ, (y,)).get_field()
    result = convert(K1, K0, 2*y + 1)
    # exponents are (x, y, z): 2y -> (0, 1, 0), 1 -> (0, 0, 0)
    check(K1, result, {(0, 1, 0): QQ(2), (0, 0, 0): QQ(1)})


def test_fraction_field_is_the_coefficient_domain():
    K0 = PolynomialRing(QQ, (y,)).get_field()
    K1 = PolynomialRing(K0, (x,))
    a = K0.from_sympy(1/(y + 1))
    result = K1.from_FractionField(a, K0)
    # 1/(y + 1) is a coefficient, so it is the constant term (x^0)
    check(K1, result, {(0,): a})


def test_constant_rational_function():
    K1 = PolynomialRing(QQ, (x, y))
    K0 = K1.get_field()
    a = K0.from_sympy(5) / K0.from_sympy(10)
    result = K1.from_FractionField(a, K0)
    # 5/10 = 1/2
    check(K1, result, {(0, 0): QQ(1, 2)})


def test_zero():
    K1 = PolynomialRing(QQ, (x,))
    K0 = K1.get_field()
    result = K1.from_FractionField(K0.zero, K0)
    # zero polynomial has no terms
    check(K1, result, {})


@pytest.mark.parametrize("domain, numer, denom", [
    (QQ, 1, x),          # 1/x
    (QQ, x, x + 1),      # x/(x + 1)
    (ZZ, x, 2),          # x/2 has a non-integer coefficient
])
def test_non_polynomial_is_not_turned_into_a_polynomial(domain, numer, denom):
    K1 = PolynomialRing(domain, (x,))
    K0 = K1.get_field()
    a = K0.from_sympy(numer) / K0.from_sympy(denom)
    try:
        result = K1.from_FractionField(a, K0)
    except Exception:
        return
    # no element of K1 equals a
    assert not K1.of_type(result)

# LOOKS WRONG: from_ComplexField is documented as converting an mpmath `mpf`, I would expect `mpc`, since `mpf` is the real type already named for from_RealField.
