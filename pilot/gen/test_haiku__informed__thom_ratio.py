# generated: haiku / informed / thom-ratio
import pytest

from fluids.two_phase_voidage import Thom

# The documented equation (Thom docstring) uses (mu_l/mu_g)^0.18.
# The implementation computes (mug/mul)^0.18. These tests follow the documented
# equation, so the viscosity-dependent tests are expected to fail against the
# current code.


def test_unit_density_and_viscosity_ratio_gives_alpha_equal_to_quality():
    # rhog/rhol = 1 -> (rhog/rhol)^0.89 = 1; mul/mug = 1 -> (mul/mug)^0.18 = 1
    # alpha = 1 / (1 + (1-x)/x) = 1 / (1/x) = x
    for x in (0.1, 0.25, 0.5, 0.75, 0.9):
        assert Thom(x, 800.0, 800.0, 1e-3, 1e-3) == pytest.approx(x, rel=1e-12)


def test_full_quality_gives_unit_void_fraction():
    # x = 1 -> (1-x)/x = 0 -> alpha = 1 / (1 + 0) = 1, for any property ratios
    assert Thom(1.0, 800.0, 2.5, 1e-3, 1e-5) == pytest.approx(1.0, rel=1e-12)
    assert Thom(1.0, 1.0, 10.0, 10.0, 1.0) == pytest.approx(1.0, rel=1e-12)


def test_density_ratio_term_with_unit_viscosity_ratio():
    # x = 0.5 -> (1-x)/x = 1
    # rhol = 1, rhog = 10 -> (rhog/rhol)^0.89 = 10^0.89
    #   10^0.89 = 10^0.9 / 10^0.01 ~= 7.94328 / 1.02329 ~= 7.76247
    # mul = mug = 1 -> viscosity term = 1
    # alpha = 1 / (1 + 7.76247) = 1 / 8.76247 ~= 0.114123
    assert Thom(0.5, 1.0, 10.0, 1.0, 1.0) == pytest.approx(0.114123, rel=1e-5)


def test_viscosity_ratio_term_with_unit_density_ratio():
    # x = 0.5 -> (1-x)/x = 1
    # rhol = rhog = 1 -> density term = 1
    # mul = 10, mug = 1 -> (mul/mug)^0.18 = 10^0.18
    #   ln(10) * 0.18 = 0.414465; exp(0.414465) ~= 1.513561
    # alpha = 1 / (1 + 1.513561) = 1 / 2.513561 ~= 0.397842
    assert Thom(0.5, 1.0, 1.0, 10.0, 1.0) == pytest.approx(0.397842, rel=1e-5)


def test_combined_density_and_viscosity_terms():
    # x = 0.5 -> (1-x)/x = 1
    # rhol = 1, rhog = 10 -> 10^0.89
    # mul = 10, mug = 1 -> 10^0.18
    # product = 10^(0.89 + 0.18) = 10^1.07 ~= 11.74898
    # alpha = 1 / (1 + 11.74898) = 1 / 12.74898 ~= 0.0784377
    assert Thom(0.5, 1.0, 10.0, 10.0, 1.0) == pytest.approx(0.0784377, rel=1e-5)


def test_documented_example_value():
    # x = 0.4 -> (1-x)/x = 0.6/0.4 = 1.5
    # rhog/rhol = 2.5/800 = 0.003125; ln(0.003125) = -5.768321
    #   0.89 * -5.768321 = -5.133406; exp(-5.133406) ~= 0.0058966
    # mul/mug = 1e-3/1e-5 = 100; 100^0.18 = 10^0.36 ~= 2.290868
    # term = 1.5 * 0.0058966 * 2.290868 ~= 0.0202617
    # alpha = 1 / (1 + 0.0202617) ~= 0.98014
    # The docstring gives 0.9801482164042417; hand arithmetic is accurate to ~2e-5.
    assert Thom(0.4, 800.0, 2.5, 1e-3, 1e-5) == pytest.approx(0.98014, abs=2e-5)


def test_higher_density_ratio_lowers_void_fraction():
    # Term (rhog/rhol)^0.89 increases with rhog, so alpha decreases.
    low = Thom(0.5, 1.0, 1.0, 1.0, 1.0)    # ratio 1 -> alpha = 0.5
    high = Thom(0.5, 1.0, 10.0, 1.0, 1.0)  # ratio 10 -> alpha ~= 0.114123
    assert high < low


def test_void_fraction_increases_with_quality():
    # For fixed properties, (1-x)/x decreases as x increases, so alpha increases.
    qualities = (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95)
    values = [Thom(x, 800.0, 2.5, 1e-3, 1e-5) for x in qualities]
    assert all(a < b for a, b in zip(values, values[1:]))


def test_void_fraction_stays_within_unit_interval():
    # alpha = 1 / (1 + positive term) lies in (0, 1] for x in (0, 1]
    for x in (0.01, 0.3, 0.5, 0.9, 1.0):
        alpha = Thom(x, 800.0, 2.5, 1e-3, 1e-5)
        assert 0.0 < alpha <= 1.0
