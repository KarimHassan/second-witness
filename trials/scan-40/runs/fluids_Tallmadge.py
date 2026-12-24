import numpy as np
import pytest

from fluids.packed_bed import Tallmadge


def test_docstring_example():
    # Re = 1000*1e-3*8e-4/1e-3 = 0.8; Re/(1-e) = 4/3; (4/3)^(5/6) = 1.270912
    # fp = (150 + 4.2*1.270912)*0.36/(0.064*0.8) = 1092.2191
    # dP = 1092.2191*1000*1e-6/8e-4 = 1365.27391
    result = Tallmadge(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3)
    assert result == pytest.approx(1365.273914420, rel=1e-9)


def test_exact_value_low_re():
    # Re = 1000*6e-4*1e-3/1e-3 = 0.6; Re/(1-e) = 0.6/0.6 = 1; 1^(5/6) = 1
    # fp = (150 + 4.2)*0.36/(0.064*0.6) = 1445.625
    # dP = 1445.625*1000*(6e-4)^2*1/1e-3 = 520.425
    result = Tallmadge(dp=1e-3, voidage=0.4, vs=6e-4, rho=1000.0, mu=1e-3)
    assert result == pytest.approx(520.425, rel=1e-10)


def test_exact_value_intermediate_re():
    # Re = 1000*0.0032*0.01/1e-3 = 32; Re/(1-e) = 64; 64^(5/6) = 32
    # fp = (150 + 4.2*32)*0.25/(0.125*32) = 17.775
    # dP = 17.775*1000*0.0032^2*1/0.01 = 18.2016
    result = Tallmadge(dp=0.01, voidage=0.5, vs=0.0032, rho=1000.0, mu=1e-3)
    assert result == pytest.approx(18.2016, rel=1e-10)


def test_exact_value_high_re_gas():
    # Re = 1.2*1.024*0.03/1.8e-5 = 2048; Re/(1-e) = 4096; 4096^(5/6) = 1024
    # fp = (150 + 4.2*1024)*0.25/(0.125*2048) = 4.346484375
    # dP = 4.346484375*1.2*1.024^2*1/0.03 = 182.304768
    result = Tallmadge(dp=0.03, voidage=0.5, vs=1.024, rho=1.2, mu=1.8e-5)
    assert result == pytest.approx(182.304768, rel=1e-10)


def test_explicit_length():
    # dP for L = 1 m is 182.304768; for L = 2.5 m: 182.304768*2.5 = 455.76192
    result = Tallmadge(dp=0.03, voidage=0.5, vs=1.024, rho=1.2, mu=1.8e-5, L=2.5)
    assert result == pytest.approx(455.76192, rel=1e-10)


def test_default_length_is_one_metre():
    # L defaults to 1.0, so both calls must agree
    args = dict(dp=2e-3, voidage=0.38, vs=0.05, rho=998.0, mu=1e-3)
    assert Tallmadge(**args) == pytest.approx(Tallmadge(L=1.0, **args), rel=1e-12)


@pytest.mark.parametrize("voidage", [0.3, 0.4, 0.5, 0.7])
@pytest.mark.parametrize("vs", [1e-4, 1e-2, 1.0, 20.0])
def test_matches_documented_equation(voidage, vs):
    # Re = 1000*vs*2e-3/1e-3 = 2000*vs, from 0.2 to 40000 (inside 0.1 to 1e5)
    # fp = (150 + 4.2*(Re/(1-e))^(5/6))*(1-e)^2/(e^3*Re)
    # dP = fp*rho*vs^2*L/dp
    dp, rho, mu, L = 2e-3, 1000.0, 1e-3, 0.7
    Re = rho * vs * dp / mu
    fp = (150.0 + 4.2 * np.power(Re / (1.0 - voidage), 5.0 / 6.0)) * (
        (1.0 - voidage) ** 2 / (voidage**3 * Re)
    )
    expected = fp * rho * vs**2 * L / dp
    result = Tallmadge(dp=dp, voidage=voidage, vs=vs, rho=rho, mu=mu, L=L)
    assert result == pytest.approx(expected, rel=1e-10)

# NOT SETTLED: At vs = 0 the documented equation divides by Re = 0, although the limit of dP is zero; should the function return 0 or raise an error?
