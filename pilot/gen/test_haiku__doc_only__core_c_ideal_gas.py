# generated: haiku / doc-only / core.c_ideal_gas
import math

import numpy as np
import pytest

from fluids.core import c_ideal_gas

# CODATA 2018 molar gas constant, J/(mol K)
R_GAS = 8.31446261815324


def _expected(T, k, MW):
    # c = sqrt(k * R_specific * T), with R_specific = R * 1000 / MW (MW in g/mol)
    r_specific = R_GAS * 1000.0 / MW
    return math.sqrt(k * r_specific * T)


def test_docstring_example_value():
    # R_s = 8.314462618 * 1000 / 28.96 = 287.1016 J/(kg K)
    # k * R_s * T = 1.4 * 287.1016 * 303 = 121788.3
    # sqrt(121788.3) = 348.982
    result = c_ideal_gas(T=303, k=1.4, MW=28.96)
    assert result == pytest.approx(348.9820953185441, rel=1e-9)


def test_matches_equation_for_docstring_inputs():
    result = c_ideal_gas(T=303, k=1.4, MW=28.96)
    assert result == pytest.approx(_expected(303, 1.4, 28.96), rel=1e-9)


def test_air_standard_temperature_hand_computed():
    # R_s = 8314.4626 / 28.96 = 287.1016
    # k * R_s = 1.4 * 287.1016 = 401.9422
    # k * R_s * T = 401.9422 * 288.15 = 115819.65
    # sqrt(115819.65) = 340.32 m/s
    result = c_ideal_gas(T=288.15, k=1.4, MW=28.96)
    assert result == pytest.approx(340.32, rel=1e-4)


def test_helium_hand_computed():
    # R_s = 8314.4626 / 4.0026 = 2077.2655
    # k * R_s = (5/3) * 2077.2655 = 3462.109
    # k * R_s * T = 3462.109 * 300 = 1038632.8
    # sqrt(1038632.8) = 1019.13 m/s
    result = c_ideal_gas(T=300.0, k=5.0 / 3.0, MW=4.0026)
    assert result == pytest.approx(1019.13, rel=1e-4)


def test_universal_gas_constant_case():
    # MW = 1000 g/mol gives R_s = R * 1000 / 1000 = R
    # k = 1, T = 1 gives c = sqrt(R) = sqrt(8.314462618) = 2.883481
    result = c_ideal_gas(T=1.0, k=1.0, MW=1000.0)
    assert result == pytest.approx(math.sqrt(R_GAS), rel=1e-9)


@pytest.mark.parametrize(
    "T, k, MW",
    [
        (250.0, 1.4, 28.96),
        (500.0, 1.3, 44.01),
        (900.0, 1.67, 4.0026),
        (75.0, 1.1, 2.016),
        (1200.0, 1.29, 131.29),
    ],
)
def test_matches_equation_over_parameter_sweep(T, k, MW):
    assert c_ideal_gas(T=T, k=k, MW=MW) == pytest.approx(
        _expected(T, k, MW), rel=1e-9
    )


def test_speed_scales_with_sqrt_temperature():
    # c(4T) / c(T) = sqrt(4) = 2
    c1 = c_ideal_gas(T=300.0, k=1.4, MW=28.96)
    c4 = c_ideal_gas(T=1200.0, k=1.4, MW=28.96)
    assert c4 / c1 == pytest.approx(2.0, rel=1e-9)


def test_speed_scales_with_sqrt_isentropic_exponent():
    # c(4k) / c(k) = sqrt(4) = 2
    c1 = c_ideal_gas(T=300.0, k=1.0, MW=28.96)
    c4 = c_ideal_gas(T=300.0, k=4.0, MW=28.96)
    assert c4 / c1 == pytest.approx(2.0, rel=1e-9)


def test_speed_scales_with_inverse_sqrt_molecular_weight():
    # c(MW/4) / c(MW) = sqrt(4) = 2, because R_s is proportional to 1/MW
    c1 = c_ideal_gas(T=300.0, k=1.4, MW=28.96)
    c_light = c_ideal_gas(T=300.0, k=1.4, MW=28.96 / 4.0)
    assert c_light / c1 == pytest.approx(2.0, rel=1e-9)


def test_molecular_weight_is_in_grams_per_mole():
    # MW in g/mol: MW_kg_per_mol = MW / 1000 would make R_s 1000x larger,
    # so c would grow by sqrt(1000). Pinning the g/mol convention.
    c_gmol = c_ideal_gas(T=300.0, k=1.4, MW=28.96)
    c_kgmol = c_ideal_gas(T=300.0, k=1.4, MW=28.96 / 1000.0)
    assert c_kgmol / c_gmol == pytest.approx(math.sqrt(1000.0), rel=1e-9)


def test_zero_temperature_gives_zero_speed():
    # c = sqrt(k * R_s * 0) = sqrt(0) = 0
    assert c_ideal_gas(T=0.0, k=1.4, MW=28.96) == pytest.approx(0.0, abs=1e-12)


def test_result_is_positive_for_physical_inputs():
    result = c_ideal_gas(T=300.0, k=1.4, MW=28.96)
    assert result > 0.0


def test_returns_python_float():
    result = c_ideal_gas(T=300.0, k=1.4, MW=28.96)
    assert isinstance(result, float)


def test_accepts_numpy_float64_inputs():
    expected = c_ideal_gas(T=300.0, k=1.4, MW=28.96)
    result = c_ideal_gas(
        T=np.float64(300.0), k=np.float64(1.4), MW=np.float64(28.96)
    )
    assert float(result) == pytest.approx(expected, rel=1e-12)


def test_heavier_gas_is_slower_at_same_conditions():
    light = c_ideal_gas(T=300.0, k=1.4, MW=2.016)
    heavy = c_ideal_gas(T=300.0, k=1.4, MW=44.01)
    assert light > heavy
