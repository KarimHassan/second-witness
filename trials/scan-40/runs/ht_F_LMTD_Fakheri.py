import numpy as np
import pytest

from ht.hx import F_LMTD_Fakheri


def test_docstring_example():
    # R = 20/70 = 2/7, P = 70/115 = 14/23, N = 1
    # W = (1 - 4/23)/(1 - 14/23) = 19/9, S = -sqrt(53)/5
    # Ft = 0.943836 (value printed in the documentation)
    result = F_LMTD_Fakheri(Thi=130, Tho=110, Tci=15, Tco=85, shells=1)
    assert result == pytest.approx(0.9438358829645933, rel=1e-10)


@pytest.mark.parametrize("shells", [1, 2, 3, 4])
def test_R_below_one(shells):
    # R = (130-110)/(85-15) = 2/7
    # P = (85-15)/(130-15) = 14/23
    # (1-PR)/(1-P) = (19/23)/(9/23) = 19/9
    # S = sqrt(4/49 + 1)/(2/7 - 1) = -sqrt(53)/5
    W = (19.0 / 9.0) ** (1.0 / shells)
    S = -np.sqrt(53.0) / 5.0
    expected = S * np.log(W) / np.log((1 + W - S + S * W) / (1 + W + S - S * W))
    result = F_LMTD_Fakheri(130, 110, 15, 85, shells=shells)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("shells", [1, 2, 3, 6])
def test_R_above_one(shells):
    # R = (150-90)/(60-30) = 2
    # P = (60-30)/(150-30) = 1/4
    # (1-PR)/(1-P) = 0.5/0.75 = 2/3
    # S = sqrt(5)/1
    W = (2.0 / 3.0) ** (1.0 / shells)
    S = np.sqrt(5.0)
    expected = S * np.log(W) / np.log((1 + W - S + S * W) / (1 + W + S - S * W))
    result = F_LMTD_Fakheri(150, 90, 30, 60, shells=shells)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("shells", [1, 2, 3, 4])
def test_R_equal_one(shells):
    # R = 20/20 = 1, P = 20/115 = 4/23
    # W' = (N - NP)/(N - NP + P) = 19N/(19N + 4)
    # W'/(1-W') = 19N/4, so (1-W')/W' = 4/(19N)
    X = 19.0 * shells / 4.0
    expected = np.sqrt(2) / X / np.log((X + 1 / np.sqrt(2)) / (X - 1 / np.sqrt(2)))
    result = F_LMTD_Fakheri(130, 110, 15, 35, shells=shells)
    assert result == pytest.approx(expected, rel=1e-10)


def test_R_equal_one_half_effectiveness():
    # R = 40/40 = 1, P = 40/80 = 0.5, N = 1
    # W' = 0.5/(0.5 + 0.5) = 0.5, W'/(1-W') = 1
    # Ft = sqrt(2)/ln((1 + 0.707107)/(1 - 0.707107))
    #    = 1.414214/1.762747 = 0.802278
    expected = np.sqrt(2) / np.log((1 + 1 / np.sqrt(2)) / (1 - 1 / np.sqrt(2)))
    result = F_LMTD_Fakheri(100, 60, 20, 60)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("offset", [-1e-6, 1e-6])
def test_continuity_near_R_equal_one(offset):
    # P = 0.5 and R = 1 +/- 2.5e-8, so Ft equals the R = 1 value
    # sqrt(2)/ln((1 + 0.707107)/(1 - 0.707107)) = 0.802278
    # to well within 1e-5
    result = F_LMTD_Fakheri(100, 60 + offset, 20, 60)
    assert result == pytest.approx(0.802278, abs=1e-5)


def test_R_one_within_rounding_error():
    # Tho is one floating-point step below 110, so R = 1 to about 1e-15
    # P = 4/23, N = 1, W'/(1-W') = 19/4
    X = 19.0 / 4.0
    expected = np.sqrt(2) / X / np.log((X + 1 / np.sqrt(2)) / (X - 1 / np.sqrt(2)))
    Tho = float(np.nextafter(110.0, 0.0))
    result = F_LMTD_Fakheri(130.0, Tho, 15.0, 35.0)
    assert result == pytest.approx(expected, rel=1e-6)


def test_default_is_one_shell():
    # Same case as the documented example with shells = 1: 0.943836
    result = F_LMTD_Fakheri(130, 110, 15, 85)
    assert result == pytest.approx(0.9438358829645933, rel=1e-10)


@pytest.mark.parametrize("shells", [1, 2, 5])
def test_isothermal_hot_side(shells):
    # R = 0, S = -1
    # Ft = -ln W / ln(2/(2W)) = -ln W / -ln W = 1
    result = F_LMTD_Fakheri(120, 120, 20, 80, shells=shells)
    assert result == pytest.approx(1.0, rel=1e-10)


@pytest.mark.parametrize("shells", [1, 2, 3])
def test_hot_cold_swap_symmetry(shells):
    # Swapping sides maps R -> 1/R and P -> PR; documented as same Ft
    direct = F_LMTD_Fakheri(150, 90, 30, 60, shells=shells)
    swapped = F_LMTD_Fakheri(Thi=30, Tho=60, Tci=150, Tco=90, shells=shells)
    assert swapped == pytest.approx(direct, rel=1e-10)


@pytest.mark.parametrize("scale, shift", [(1.0, 273.15), (1.8, 32.0)])
def test_independent_of_temperature_units(scale, shift):
    # R and P are ratios of differences, so Ft stays 0.943836
    temps = [scale * T + shift for T in (130, 110, 15, 85)]
    result = F_LMTD_Fakheri(*temps)
    assert result == pytest.approx(0.9438358829645933, rel=1e-9)


def test_more_shells_approach_counterflow():
    # As N grows, Ft rises towards 1 (pure counterflow)
    results = [F_LMTD_Fakheri(150, 90, 30, 60, shells=N) for N in (1, 2, 4, 20)]
    assert np.all(np.diff(results) > 0)
    assert results[-1] == pytest.approx(1.0, abs=1e-3)

# NOT SETTLED: For temperatures that the given number of shells cannot achieve (a logarithm argument is zero or negative), should the function raise, return NaN, or return something else? I would expect a clear error.
# NOT SETTLED: With an isothermal cold side (Tco == Tci, Thi != Tho), R is infinite and the equation cannot be evaluated directly; should the function return the limit of 1 (as the documented hot/cold symmetry implies) or raise?
