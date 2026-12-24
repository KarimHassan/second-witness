# generated: haiku / undocumented / thom-ratio
import numpy as np
import pytest

from fluids.two_phase_voidage import Thom


def test_equal_densities_and_viscosities_gives_void_equal_to_quality():
    # With all ratios equal to 1, (1-x)/x * 1 * 1 gives alpha = 1/(1 + (1-x)/x) = x.
    for x in (0.1, 0.25, 0.5, 0.75, 0.9):
        assert Thom(x, 1000.0, 1000.0, 1e-3, 1e-3) == pytest.approx(x, rel=1e-12)


def test_hand_computed_value_density_ratio_4():
    # x=0.5, rhog/rhol=4, mug/mul=1: alpha = 1/(1 + 4**0.89) ~= 0.225508
    result = Thom(0.5, 1000.0, 4000.0, 1e-3, 1e-3)
    assert result == pytest.approx(0.225508, abs=1e-4)


def test_hand_computed_value_viscosity_ratio_2():
    # x=0.5, rhog/rhol=1, mug/mul=2: alpha = 1/(1 + 2**0.18) ~= 0.468849
    result = Thom(0.5, 1000.0, 1000.0, 1e-3, 2e-3)
    assert result == pytest.approx(0.468849, abs=1e-4)


def test_hand_computed_value_density_ratio_2():
    # x=0.5, rhog/rhol=2, mug/mul=1: alpha = 1/(1 + 2**0.89) ~= 0.350463
    result = Thom(0.5, 1000.0, 2000.0, 1e-3, 1e-3)
    assert result == pytest.approx(0.350463, abs=1e-4)


def test_full_quality_gives_unit_void_fraction():
    # x=1 means no liquid, so the (1-x) term vanishes and alpha = 1.
    assert Thom(1.0, 1000.0, 1.2, 1e-3, 1.8e-5) == pytest.approx(1.0, rel=1e-12)


def test_result_is_between_zero_and_one_for_valid_quality():
    xs = np.linspace(0.01, 1.0, 100)
    for x in xs:
        alpha = Thom(float(x), 1000.0, 1.2, 1e-3, 1.8e-5)
        assert 0.0 < alpha <= 1.0


def test_void_fraction_is_nondecreasing_in_quality():
    xs = np.linspace(0.01, 1.0, 200)
    alphas = np.array([Thom(float(x), 1000.0, 1.2, 1e-3, 1.8e-5) for x in xs])
    assert np.all(np.diff(alphas) >= 0.0)


def test_void_fraction_decreases_with_increasing_gas_density():
    rhog_values = np.array([0.5, 1.0, 2.0, 5.0, 10.0])
    alphas = np.array([Thom(0.3, 1000.0, float(r), 1e-3, 1e-5) for r in rhog_values])
    assert np.all(np.diff(alphas) < 0.0)


def test_void_fraction_decreases_with_increasing_gas_viscosity():
    mug_values = np.array([1e-5, 2e-5, 5e-5, 1e-4])
    alphas = np.array([Thom(0.3, 1000.0, 1.2, 1e-3, float(m)) for m in mug_values])
    assert np.all(np.diff(alphas) < 0.0)


def test_scaling_of_density_term_matches_power_law():
    # Doubling rhog/rhol multiplies the denominator's density term by 2**0.89.
    x = 0.4
    base = Thom(x, 1000.0, 1000.0, 1e-3, 1e-3)
    doubled = Thom(x, 1000.0, 2000.0, 1e-3, 1e-3)
    expected_base_term = (1.0 - x) / x
    expected = 1.0 / (1.0 + expected_base_term * 2.0 ** 0.89)
    assert doubled == pytest.approx(expected, rel=1e-12)
    assert doubled < base


def test_scaling_of_viscosity_term_matches_power_law():
    # Doubling mug/mul multiplies the denominator's viscosity term by 2**0.18.
    x = 0.4
    expected = 1.0 / (1.0 + (1.0 - x) / x * 2.0 ** 0.18)
    assert Thom(x, 1000.0, 1000.0, 1e-3, 2e-3) == pytest.approx(expected, rel=1e-12)
