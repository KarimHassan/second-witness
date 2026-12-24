import numpy as np
import pytest

from fluids.core import Lewis


def check(result, expected):
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=0)


def test_documented_example_alpha():
    # 19.1e-6 / 22.6e-6 = 19.1 / 22.6 = 0.8451327433628318
    check(Lewis(D=22.6e-6, alpha=19.1e-6), 0.8451327433628318)


def test_documented_example_properties():
    # 0.2 / (800 * 2200 * 22.6e-6) = 0.2 / 39.776
    check(Lewis(D=22.6e-6, rho=800.0, k=0.2, Cp=2200.0), 0.2 / 39.776)


@pytest.mark.parametrize(
    "D, alpha, expected",
    [
        (1e-5, 2e-5, 2.0),  # 2e-5 / 1e-5 = 2
        (2e-5, 1e-5, 0.5),  # 1e-5 / 2e-5 = 0.5
        (3e-5, 3e-5, 1.0),  # 3e-5 / 3e-5 = 1
        (1e-9, 1e-4, 1e5),  # 1e-4 / 1e-9 = 1e5
        (1e-4, 1e-9, 1e-5),  # 1e-9 / 1e-4 = 1e-5
    ],
)
def test_alpha_over_diffusivity(D, alpha, expected):
    check(Lewis(D=D, alpha=alpha), expected)


@pytest.mark.parametrize(
    "D, k, rho, Cp, expected",
    [
        # 0.6 / (1000 * 4000 * 2e-9) = 0.6 / 0.008 = 75
        (2e-9, 0.6, 1000.0, 4000.0, 75.0),
        # 0.025 / (1.25 * 1000 * 2.5e-5) = 0.025 / 0.03125 = 0.8
        (2.5e-5, 0.025, 1.25, 1000.0, 0.8),
        # 400 / (8000 * 500 * 1e-6) = 400 / 4 = 100
        (1e-6, 400.0, 8000.0, 500.0, 100.0),
    ],
)
def test_conductivity_over_rho_cp_diffusivity(D, k, rho, Cp, expected):
    check(Lewis(D=D, k=k, rho=rho, Cp=Cp), expected)


def test_positional_D_and_alpha():
    # signature order is (D, alpha): 4e-5 / 1e-5 = 4
    check(Lewis(1e-5, 4e-5), 4.0)


def test_equals_schmidt_over_prandtl():
    mu, rho, Cp, k, D = 1e-3, 1000.0, 4000.0, 0.5, 1e-9
    # Sc = mu / (rho * D) = 1e-3 / (1000 * 1e-9) = 1000
    # Pr = Cp * mu / k = 4000 * 1e-3 / 0.5 = 8
    # Le = Sc / Pr = 1000 / 8 = 125
    check(Lewis(D=D, k=k, rho=rho, Cp=Cp), 125.0)


def test_both_input_sets_agree_when_consistent():
    # alpha = 0.6 / (1000 * 4000) = 1.5e-7; Le = 1.5e-7 / 2e-9 = 75
    check(Lewis(D=2e-9, alpha=1.5e-7), 75.0)
    check(Lewis(D=2e-9, k=0.6, rho=1000.0, Cp=4000.0), 75.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"k": 0.6},
        {"k": 0.6, "rho": 1000.0},
        {"k": 0.6, "Cp": 4000.0},
        {"rho": 1000.0, "Cp": 4000.0},
    ],
)
def test_incomplete_inputs_raise(kwargs):
    with pytest.raises(Exception):
        Lewis(D=2e-9, **kwargs)


# NOT SETTLED: When alpha and all of k, rho and Cp are given but alpha differs from k/(rho*Cp), should the function use alpha, use k/(rho*Cp), or raise an error?
