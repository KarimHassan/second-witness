# generated: haiku / doc-only / two_phase_voidage.Thom
import pytest
from fluids.two_phase_voidage import Thom


def test_unit_density_and_viscosity_ratio_gives_alpha_equal_to_quality():
    # rhog/rhol = 1 and mul/mug = 1, so both power terms are 1.
    # alpha = [1 + (1-x)/x]^-1 = [1/x]^-1 = x
    for x in (0.1, 0.3, 0.5, 0.9):
        assert Thom(x, 1000.0, 1000.0, 1e-3, 1e-3) == pytest.approx(x, rel=1e-12)


def test_quality_one_gives_unit_void_fraction():
    # x = 1 -> (1-x)/x = 0 -> bracket = 1 -> alpha = 1
    assert Thom(1.0, 800.0, 2.5, 1e-3, 1e-5) == pytest.approx(1.0, rel=1e-12)


def test_density_ratio_term_hand_computed():
    # x = 0.5 -> (1-x)/x = 1
    # rhog/rhol = 10/1000 = 0.01, mul/mug = 1 -> F = 0.01^0.89 = 10^(2*-0.89) = 10^-1.78 ≈ 0.0165959
    # alpha = 1/(1 + 0.0165959) = 1/1.0165959 ≈ 0.983675
    assert Thom(0.5, 1000.0, 10.0, 1e-3, 1e-3) == pytest.approx(0.983675, abs=1e-5)


def test_viscosity_ratio_term_hand_computed():
    # x = 0.5 -> (1-x)/x = 1
    # rhog/rhol = 1 -> density term = 1
    # mul/mug = 1e-2/1e-6 = 1e4 -> F = (1e4)^0.18 = 10^0.72 ≈ 5.24807
    # alpha = 1/(1 + 5.24807) = 1/6.24807 ≈ 0.160049
    assert Thom(0.5, 1000.0, 1000.0, 1e-2, 1e-6) == pytest.approx(0.160049, abs=1e-5)


def test_docstring_example_value_hand_computed():
    # x = 0.4 -> (1-x)/x = 0.6/0.4 = 1.5
    # rhog/rhol = 2.5/800 = 0.003125 -> (0.003125)^0.89 ≈ 0.0058965
    # mul/mug = 1e-3/1e-5 = 100 -> 100^0.18 = 10^0.36 ≈ 2.290868
    # F = 1.5 * 0.0058965 * 2.290868 ≈ 0.020261
    # alpha = 1/1.020261 ≈ 0.98015
    assert Thom(0.4, 800.0, 2.5, 1e-3, 1e-5) == pytest.approx(0.98015, abs=1e-4)


def test_void_fraction_increases_with_quality():
    # Holding fluid properties fixed, (1-x)/x decreases as x increases,
    # so the bracket decreases and alpha increases.
    xs = [0.05, 0.2, 0.4, 0.6, 0.8, 0.95]
    vals = [Thom(x, 800.0, 2.5, 1e-3, 1e-5) for x in xs]
    assert all(b > a for a, b in zip(vals, vals[1:]))


def test_void_fraction_decreases_with_gas_to_liquid_density_ratio():
    # Bracket grows with (rhog/rhol)^0.89, so alpha falls as rhog rises.
    rhogs = [1.0, 10.0, 100.0]
    vals = [Thom(0.5, 1000.0, rg, 1e-3, 1e-3) for rg in rhogs]
    assert all(b < a for a, b in zip(vals, vals[1:]))


def test_void_fraction_decreases_with_liquid_to_gas_viscosity_ratio():
    # Bracket grows with (mul/mug)^0.18, so alpha falls as mul rises.
    muls = [1e-4, 1e-3, 1e-2]
    vals = [Thom(0.5, 1000.0, 1000.0, ml, 1e-5) for ml in muls]
    assert all(b < a for a, b in zip(vals, vals[1:]))


def test_void_fraction_bounded_between_zero_and_one():
    # Bracket >= 1 for 0 < x <= 1 with positive properties, so 0 < alpha <= 1.
    for x in (0.001, 0.1, 0.5, 0.9, 1.0):
        alpha = Thom(x, 800.0, 2.5, 1e-3, 1e-5)
        assert 0.0 < alpha <= 1.0


def test_returns_float():
    result = Thom(0.4, 800.0, 2.5, 1e-3, 1e-5)
    assert isinstance(result, float)
