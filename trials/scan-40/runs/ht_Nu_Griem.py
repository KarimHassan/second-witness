import numpy as np
import pytest

from ht.conv_supercritical import Nu_Griem


def expected_nu(Re, Pr, w):
    # Documented equation: Nu = 0.0169 * Re^0.8356 * Pr^0.432 * w
    return 0.0169 * Re**0.8356 * Pr**0.432 * w


def test_docstring_reference_value_without_enthalpy():
    # 1e5^0.8356 = 10^4.178 ~ 15066.1; 1.2^0.432 ~ 1.08195
    # 0.0169 * 15066.1 * 1.08195 * 1 ~ 275.482
    assert Nu_Griem(1e5, 1.2) == pytest.approx(275.4818576600527, rel=1e-10)


@pytest.mark.parametrize(
    "Re, Pr",
    [
        (1e4, 0.8),  # 0.0169 * 1e4^0.8356 * 0.8^0.432 * 1
        (5e4, 2.0),  # 0.0169 * 8442.3 * 1.34910 ~ 192.48
        (1e5, 1.0),  # 0.0169 * 15066.1 * 1 ~ 254.62
        (5e5, 5.0),  # 0.0169 * 5e5^0.8356 * 5^0.432 * 1
        (1e6, 10.0),  # 0.0169 * 1e6^0.8356 * 10^0.432 * 1
    ],
)
def test_equation_without_enthalpy(Re, Pr):
    assert Nu_Griem(Re, Pr) == pytest.approx(expected_nu(Re, Pr, 1.0), rel=1e-10)


def test_explicit_none_enthalpy_gives_unit_omega():
    # H not provided: w = 1, so Nu ~ 275.482 * 1
    assert Nu_Griem(1e5, 1.2, H=None) == pytest.approx(275.4818576600527, rel=1e-10)


@pytest.mark.parametrize("H", [0.0, 5e5, 1e6, 1.5e6, 1.539999e6])
def test_low_enthalpy_omega_is_082(H):
    # H < 1.54e6: w = 0.82; 275.4818576600527 * 0.82 ~ 225.895
    assert Nu_Griem(1e5, 1.2, H) == pytest.approx(275.4818576600527 * 0.82, rel=1e-10)


@pytest.mark.parametrize("H", [1.740001e6, 1.8e6, 2.5e6, 3.5e6])
def test_high_enthalpy_omega_is_one(H):
    # H > 1.74e6: w = 1; 275.4818576600527 * 1 ~ 275.482
    assert Nu_Griem(1e5, 1.2, H) == pytest.approx(275.4818576600527, rel=1e-10)


@pytest.mark.parametrize(
    "H, w",
    [
        (1.54e6, 0.82),  # 0.82 + 9e-7 * 0 = 0.82; Nu ~ 225.895
        (1.59e6, 0.865),  # 0.82 + 9e-7 * 5e4 = 0.865; Nu ~ 238.292
        (1.64e6, 0.91),  # 0.82 + 9e-7 * 1e5 = 0.91; Nu ~ 250.688
        (1.69e6, 0.955),  # 0.82 + 9e-7 * 1.5e5 = 0.955; Nu ~ 263.085
        (1.74e6, 1.0),  # 0.82 + 9e-7 * 2e5 = 1.00; Nu ~ 275.482
    ],
)
def test_intermediate_enthalpy_linear_omega(H, w):
    assert Nu_Griem(1e5, 1.2, H) == pytest.approx(275.4818576600527 * w, rel=1e-10)


@pytest.mark.parametrize("H_edge", [1.54e6, 1.74e6])
def test_continuous_at_omega_limits(H_edge):
    # Both branches give the same w at each limit (0.82 and 1.00).
    # A 2e-3 J/kg step changes w by at most 9e-7 * 2e-3 = 1.8e-9.
    below = Nu_Griem(1e5, 1.2, H_edge - 1e-3)
    above = Nu_Griem(1e5, 1.2, H_edge + 1e-3)
    assert above == pytest.approx(below, rel=1e-8)


def test_monotonic_non_decreasing_in_enthalpy():
    # w rises from 0.82 to 1 and never falls
    values = np.array([Nu_Griem(1e5, 1.2, float(H)) for H in np.linspace(1.4e6, 1.9e6, 101)])
    assert np.all(np.diff(values) >= -1e-9)


def test_reynolds_exponent():
    # Nu(2 Re) / Nu(Re) = 2^0.8356
    ratio = Nu_Griem(2e5, 1.2) / Nu_Griem(1e5, 1.2)
    assert ratio == pytest.approx(2**0.8356, rel=1e-10)


def test_prandtl_exponent():
    # Nu(2 Pr) / Nu(Pr) = 2^0.432
    ratio = Nu_Griem(1e5, 2.4) / Nu_Griem(1e5, 1.2)
    assert ratio == pytest.approx(2**0.432, rel=1e-10)


# NOT SETTLED: The omega thresholds are tied to a 1967-IFC reference point, but the required enthalpy datum for H is not stated; should a caller using IAPWS-95 or IF97 enthalpies pass them unchanged, or apply an offset (and if so, what value)?
