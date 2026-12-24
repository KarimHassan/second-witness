# generated: astra / doc-only / friction.Haaland
import numpy as np
import pytest

from fluids.friction import Haaland


@pytest.mark.parametrize(
    "Re",
    [4e3, 5e3, 1e4, 2.5e4, 1e5, 3.75e5, 1e6, 1e7, 5e7, 1e8],
)
@pytest.mark.parametrize(
    "eD",
    [1e-6, 5e-6, 1e-5, 1e-4, 7.5e-4, 1e-3, 5e-3, 1e-2, 2.5e-2, 5e-2],
)
def test_haaland_documented_equation(Re, eD):
    # (eD / 3.7)^1.11 = exp(1.11 * ln(eD / 3.7))
    roughness_term = np.exp(1.11 * np.log(eD / 3.7))
    # x = (eD / 3.7)^1.11 + 6.9 / Re
    x = roughness_term + 6.9 / Re
    # f_D = [-1.8 * log10(x)]^-2 = [ln(10) / (1.8 * ln(x))]^2
    expected = (np.log(10.0) / (1.8 * np.log(x))) ** 2

    assert Haaland(Re, eD) == pytest.approx(expected, rel=1e-13, abs=0.0)


def test_haaland_documented_example():
    # f_D = [-1.8 * log10((0.0001 / 3.7)^1.11 + 6.9 / 100000)]^-2
    expected = 0.018265053014793857

    assert Haaland(1e5, 1e-4) == pytest.approx(expected, rel=1e-14, abs=0.0)


@pytest.mark.parametrize(
    "Re, exponent",
    [
        (4e3, 2.0),
        (1e4, 2.5),
        (1e5, 3.0),
        (1e6, 4.0),
        (1e7, 5.0),
        (1e8, 6.0),
    ],
)
def test_haaland_known_logarithm(Re, exponent):
    # Choose eD so that (eD / 3.7)^1.11 + 6.9 / Re = 10^-exponent.
    eD = 3.7 * (10.0 ** (-exponent) - 6.9 / Re) ** (1.0 / 1.11)
    assert 1e-6 <= eD <= 5e-2

    # f_D = [-1.8 * log10(10^-exponent)]^-2 = 1 / (1.8 * exponent)^2
    expected = 1.0 / (1.8 * exponent) ** 2

    assert Haaland(Re, eD) == pytest.approx(expected, rel=1e-13, abs=0.0)


@pytest.mark.parametrize("Re", [4e3, 1e4, 1e5, 1e6, 1e7])
def test_haaland_equal_roughness_and_reynolds_terms(Re):
    # Choose eD so that (eD / 3.7)^1.11 = 6.9 / Re.
    eD = 3.7 * (6.9 / Re) ** (1.0 / 1.11)
    assert 1e-6 <= eD <= 5e-2

    # f_D = [-1.8 * log10(6.9 / Re + 6.9 / Re)]^-2
    #     = 1 / [1.8 * log10(Re / 13.8)]^2
    expected = 1.0 / (1.8 * np.log10(Re / 13.8)) ** 2

    assert Haaland(Re, eD) == pytest.approx(expected, rel=1e-13, abs=0.0)
