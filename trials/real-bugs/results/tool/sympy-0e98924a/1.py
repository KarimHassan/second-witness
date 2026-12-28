import pytest
from sympy import symbols, ZZ, QQ
from sympy.polys.domains.polynomialring import PolynomialRing
from sympy.polys.polyerrors import CoercionFailed

x, y, z, t = symbols("x y z t")


def make(domain, gens):
    """Return a polynomial ring and the fraction field over the same generators."""
    ring = PolynomialRing(domain, gens)
    return ring, ring.get_field()


def check(K1, K0, expr, expected):
    result = K1.from_FractionField(K0.from_sympy(expr), K0)
    assert result is not None
    assert K1.of_type(result)
    assert K1.to_dict(result) == expected


def check_rejected(K1, K0, expr):
    """A value outside the target ring must not be turned into a polynomial."""
    a = K0.from_sympy(expr)
    try:
        result = K1.from_FractionField(a, K0)
    except CoercionFailed:
        return
    assert result is None


@pytest.mark.parametrize("domain", [ZZ, QQ])
def test_polynomial_with_unit_denominator(domain):
    K1, K0 = make(domain, (x, y))
    # x**2 + 2*y - 3 has exponents (2,0), (0,1), (0,0)
    check(K1, K0, x**2 + 2*y - 3,
          {(2, 0): domain(1), (0, 1): domain(2), (0, 0): domain(-3)})


@pytest.mark.parametrize("domain", [ZZ, QQ])
def test_denominator_cancels(domain):
    K1, K0 = make(domain, (x, y))
    # (x**2 - y**2)/(x - y) = x + y
    check(K1, K0, (x**2 - y**2)/(x - y),
          {(1, 0): domain(1), (0, 1): domain(1)})


def test_multivariate_factor_cancels():
    K1, K0 = make(QQ, (x, y))
    # (x*y + 1)*(x + y) / (x + y) = x*y + 1
    check(K1, K0, (x**2*y + x*y**2 + x + y)/(x + y),
          {(1, 1): QQ(1), (0, 0): QQ(1)})


def test_constant_denominator_over_QQ():
    K1, K0 = make(QQ, (x, y))
    # (x + 3*y)/2 = (1/2)*x + (3/2)*y
    check(K1, K0, (x + 3*y)/2, {(1, 0): QQ(1, 2), (0, 1): QQ(3, 2)})


def test_exact_constant_division_over_ZZ():
    K1, K0 = make(ZZ, (x,))
    # (4*x + 6)/2 = 2*x + 3
    check(K1, K0, (4*x + 6)/2, {(1,): ZZ(2), (0,): ZZ(3)})


def test_negative_constant_denominator():
    K1, K0 = make(QQ, (x,))
    # (x - 4)/(-2) = -(1/2)*x + 2
    check(K1, K0, (x - 4)/(-2), {(1,): QQ(-1, 2), (0,): QQ(2)})


def test_zero():
    K1, K0 = make(QQ, (x, y))
    result = K1.from_FractionField(K0.from_sympy(x - x), K0)
    # 0 has no terms
    assert result == K1.zero


def test_one():
    K1, K0 = make(ZZ, (x, y))
    # (x + y)/(x + y) = 1
    result = K1.from_FractionField(K0.from_sympy(x + y)/K0.from_sympy(x + y), K0)
    assert result == K1.one


def test_integer_field_into_rational_ring():
    K1 = PolynomialRing(QQ, (x,))
    K0 = PolynomialRing(ZZ, (x,)).get_field()
    # 3*x + 5 keeps its coefficients in QQ
    check(K1, K0, 3*x + 5, {(1,): QQ(3), (0,): QQ(5)})


def test_integer_field_constant_denominator_into_rational_ring():
    K1 = PolynomialRing(QQ, (x,))
    K0 = PolynomialRing(ZZ, (x,)).get_field()
    # (x + 1)/2 = (1/2)*x + 1/2, which lies in QQ[x]
    check(K1, K0, (x + 1)/2, {(1,): QQ(1, 2), (0,): QQ(1, 2)})


def test_generators_in_different_order():
    K1 = PolynomialRing(QQ, (x, y))
    K0 = PolynomialRing(QQ, (y, x)).get_field()
    # in (x, y) order: x**2*y -> (2,1), 3*y -> (0,1)
    check(K1, K0, x**2*y + 3*y, {(2, 1): QQ(1), (0, 1): QQ(3)})


def test_into_ring_with_more_generators():
    K1 = PolynomialRing(QQ, (x, y))
    K0 = PolynomialRing(QQ, (x,)).get_field()
    # in (x, y) order: x**2 -> (2,0), 1 -> (0,0)
    check(K1, K0, x**2 + 1, {(2, 0): QQ(1), (0, 0): QQ(1)})


def test_ground_domain_element_becomes_constant():
    K0 = PolynomialRing(QQ, (t,)).get_field()
    K1 = PolynomialRing(K0, (z,))
    a = K0.from_sympy(1/(t + 1))
    result = K1.from_FractionField(a, K0)
    assert K1.of_type(result)
    # a is a coefficient, so it is the single term of degree 0 in z
    assert K1.to_dict(result) == {(0,): a}


@pytest.mark.parametrize("expr", [1/x, x/y, (x**2 + 1)/(x + y)])
def test_non_polynomial_is_rejected(expr):
    K1, K0 = make(QQ, (x, y))
    check_rejected(K1, K0, expr)


@pytest.mark.parametrize("expr", [x/2, (2*x + 1)/2])
def test_non_integer_coefficients_rejected_over_ZZ(expr):
    K1, K0 = make(ZZ, (x,))
    check_rejected(K1, K0, expr)
