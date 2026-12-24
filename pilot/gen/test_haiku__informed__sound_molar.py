# generated: haiku / informed / sound-molar
import math

import numpy as np
import pytest

from fluids.core import c_ideal_gas

# Universal gas constant, J/(mol K). The documented specific gas constant is
# R_specific = R * 1000 / MW with MW in g/mol, so R_specific is in J/(kg K).
R_UNIVERSAL = 8.314462618


def _c_from_equation(T, k, MW):
    # c = sqrt(k * R_specific * T), R_specific = R * 1000 / MW
    return math.sqrt(k * (R_UNIVERSAL * 1000.0 / MW) * T)


def test_air_standard_conditions_hand_computed():
    # R_specific = 8.314462618 * 1000 / 28.96 = 287.1016098 J/(kg K)
    # k * R_specific = 1.4 * 287.1016098 = 401.9422537
    # k * R_specific * T = 401.9422537 * 303 = 121788.50285
    # sqrt(121788.50285) = 348.9820954 (348.98^2 = 121787.0404; residual 1.46245 / 697.96 = 0.0020954)
    expected = 348.9820954
    assert c_ideal_gas(T=303, k=1.4, MW=28.96) == pytest.approx(expected, rel=1e-7)


def test_unit_molecular_weight_kmol_case_hand_computed():
    # MW = 1000 g/mol gives R_specific = R * 1000 / 1000 = R = 8.314462618
    # k = 1, T = 1: c = sqrt(8.314462618) = 2.883481
    # Check: 2.883481^2 = 8.3144627, matching R to about 1e-8.
    expected = 2.883481
    assert c_ideal_gas(T=1.0, k=1.0, MW=1000.0) == pytest.approx(expected, rel=1e-6)


def test_monatomic_helium_hand_computed():
    # MW = 4 g/mol, k = 5/3, T = 300 K
    # R_specific = 8314.462618 / 4 = 2078.6156545
    # k * R_specific = 2078.6156545 * 5 / 3 = 3464.3594242
    # k * R_specific * T = 3464.3594242 * 300 = 1039307.8273
    # sqrt(1039307.8273) = 1019.46448 (1019^2 = 1038361; residual 946.8273 / 2038 = 0.46460; minus 0.46460^2 / 2038 = 0.000106)
    expected = 1019.4645
    assert c_ideal_gas(T=300.0, k=5.0 / 3.0, MW=4.0) == pytest.approx(expected, rel=1e-6)


def test_zero_temperature_gives_zero_speed():
    # c = sqrt(k * R_specific * 0) = sqrt(0) = 0
    assert c_ideal_gas(T=0.0, k=1.4, MW=28.96) == pytest.approx(0.0, abs=1e-12)


def test_zero_isentropic_exponent_gives_zero_speed():
    # c = sqrt(0 * R_specific * T) = sqrt(0) = 0
    assert c_ideal_gas(T=300.0, k=0.0, MW=28.96) == pytest.approx(0.0, abs=1e-12)


def test_speed_scales_with_square_root_of_temperature():
    # c(4T) = sqrt(4) * c(T) = 2 * c(T)
    # Example: c(303) = 348.9820954, so c(1212) = 697.9641908
    c1 = c_ideal_gas(T=303.0, k=1.4, MW=28.96)
    c4 = c_ideal_gas(T=4 * 303.0, k=1.4, MW=28.96)
    assert c4 == pytest.approx(2.0 * c1, rel=1e-12)


def test_speed_scales_with_square_root_of_isentropic_exponent():
    # c(4k) = sqrt(4) * c(k) = 2 * c(k)
    c1 = c_ideal_gas(T=300.0, k=1.2, MW=28.96)
    c4 = c_ideal_gas(T=300.0, k=4.8, MW=28.96)
    assert c4 == pytest.approx(2.0 * c1, rel=1e-12)


def test_speed_scales_with_inverse_square_root_of_molecular_weight():
    # c(4 MW) = c(MW) / sqrt(4) = c(MW) / 2
    c1 = c_ideal_gas(T=300.0, k=1.4, MW=7.0)
    c4 = c_ideal_gas(T=300.0, k=1.4, MW=28.0)
    assert c4 == pytest.approx(c1 / 2.0, rel=1e-12)


def test_square_of_speed_equals_k_R_T_over_MW():
    # c^2 = k * R_specific * T = k * (R * 1000 / MW) * T
    T, k, MW = 350.0, 1.31, 44.01
    c = c_ideal_gas(T=T, k=k, MW=MW)
    assert c * c == pytest.approx(k * R_UNIVERSAL * 1000.0 * T / MW, rel=1e-12)


@pytest.mark.parametrize(
    "T, k, MW",
    [
        (250.0, 1.4, 28.96),   # air, cold
        (300.0, 1.67, 4.0026), # helium
        (400.0, 1.3, 44.01),   # CO2
        (500.0, 1.4, 2.016),   # hydrogen
        (1000.0, 1.25, 18.02), # steam-like
    ],
)
def test_matches_equation_for_gas_grid(T, k, MW):
    # c = sqrt(k * (R * 1000 / MW) * T), evaluated independently in the helper
    assert c_ideal_gas(T=T, k=k, MW=MW) == pytest.approx(
        _c_from_equation(T, k, MW), rel=1e-12
    )


def test_speed_increases_with_temperature():
    temps = np.linspace(100.0, 1000.0, 10)
    speeds = [c_ideal_gas(T=float(T), k=1.4, MW=28.96) for T in temps]
    assert all(b > a for a, b in zip(speeds, speeds[1:]))


def test_speed_is_positive_for_physical_inputs():
    assert c_ideal_gas(T=300.0, k=1.4, MW=28.96) > 0.0


def test_returns_float():
    assert isinstance(c_ideal_gas(T=300.0, k=1.4, MW=28.96), float)
