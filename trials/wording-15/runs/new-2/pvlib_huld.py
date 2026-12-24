import numpy as np
import pytest

from pvlib.pvarray import huld


# Custom coefficients (in watts) used with pdc0 = 200 W
K = (-3.0, -7.0, -0.9, 0.03, 0.04, 0.001)


@pytest.mark.parametrize("index, expected", [
    # G' = 0.5, T' = 10, L = ln(0.5) = -0.69314718056, L^2 = 0.48045301392
    # 0.5 * (100 + L)
    (0, 49.65342640972),
    # 0.5 * (100 + L^2)
    (1, 50.24022650696),
    # 0.5 * (100 + 10)
    (2, 55.0),
    # 0.5 * (100 + 10 * L)
    (3, 46.5342640972),
    # 0.5 * (100 + 10 * L^2)
    (4, 52.4022650696),
    # 0.5 * (100 + 10^2)
    (5, 100.0),
])
def test_each_term_in_isolation(index, expected):
    k = [0.0] * 6
    k[index] = 1.0
    result = huld(500.0, 35.0, 100.0, k=tuple(k))
    assert result == pytest.approx(expected, rel=1e-9)


def test_all_terms_combined():
    # G' = 0.5, T' = 10
    # 200 + 2.0794415417 - 3.3631710974 - 9 - 0.2079441542
    #     + 0.1921812056 + 0.1 = 189.8005074957
    # times 0.5 = 94.90025374785
    result = huld(500.0, 35.0, 200.0, k=K)
    assert result == pytest.approx(94.90025374785, rel=1e-9)


@pytest.mark.parametrize("index, expected", [
    # T' = 15 - 25 = -10, G' = 0.5
    # 0.5 * (100 - 10)
    (2, 45.0),
    # 0.5 * (100 + (-10)^2)
    (5, 100.0),
])
def test_temperature_below_reference(index, expected):
    k = [0.0] * 6
    k[index] = 1.0
    result = huld(500.0, 15.0, 100.0, k=tuple(k))
    assert result == pytest.approx(expected, rel=1e-9)


def test_irradiance_above_reference():
    # G' = 1.2, ln(1.2) = 0.1823215568
    # 1.2 * (100 + 10 * 0.1823215568) = 122.187858682
    result = huld(1200.0, 25.0, 100.0, k=(10.0, 0, 0, 0, 0, 0))
    assert result == pytest.approx(122.187858682, rel=1e-9)


def test_reference_conditions_custom_k():
    # G' = 1, ln(1) = 0, T' = 0, so P = pdc0 = 200
    assert huld(1000.0, 25.0, 200.0, k=K) == pytest.approx(200.0)


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_reference_conditions_default_k(cell_type, k_version):
    # G' = 1, T' = 0, so P = pdc0 = 250
    result = huld(1000.0, 25.0, 250.0, cell_type=cell_type,
                  k_version=k_version)
    assert result == pytest.approx(250.0)


@pytest.mark.parametrize("cell_type, expected", [
    # PVGIS k', G' = 0.2, T' = 20, L = ln(0.2) = -1.6094379124
    # 200 * (1 + 0.0277418813 - 0.1048161008 - 0.09404
    #        - 0.0047961250 + 0.0088069873 + 0.002)
    ("cSi", 166.97932857),
    # 200 * (1 + 0.0089388182 - 0.1003064052 - 0.07446
    #        + 0.0291308262 - 0.0650680947 + 0.0004)
    ("CIS", 159.72702889),
    # 200 * (1 + 0.0751430467 - 0.1886871135 - 0.04524
    #        - 0.0088840973 + 0.0082371235 - 0.0024)
    ("CdTe", 167.63379188),
])
def test_default_coefficients_pvgis5(cell_type, expected):
    result = huld(200.0, 45.0, 1000.0, cell_type=cell_type)
    assert result == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("cell_type", ["cSi", "CIS", "CdTe"])
@pytest.mark.parametrize("k_version", ["pvgis5", "pvgis6"])
def test_default_k_scales_with_pdc0(cell_type, k_version):
    # k = pdc0 * k', so P is proportional to pdc0: P(300) = 3 * P(100)
    small = huld(400.0, 40.0, 100.0, cell_type=cell_type,
                 k_version=k_version)
    large = huld(400.0, 40.0, 300.0, cell_type=cell_type,
                 k_version=k_version)
    assert large == pytest.approx(3.0 * small, rel=1e-9)


def test_explicit_k_takes_precedence_over_cell_type():
    # same arithmetic as test_all_terms_combined
    result = huld(500.0, 35.0, 200.0, k=K, cell_type="cSi")
    assert result == pytest.approx(94.90025374785, rel=1e-9)


def test_array_inputs():
    irradiance = np.array([1000.0, 500.0])
    temperature = np.array([25.0, 35.0])
    # reference conditions: 200; second point: 94.90025374785
    result = huld(irradiance, temperature, 200.0, k=K)
    np.testing.assert_allclose(result, [200.0, 94.90025374785], rtol=1e-9)


def test_missing_k_and_cell_type_raises():
    with pytest.raises(ValueError):
        huld(1000.0, 25.0, 200.0)


# WORDING: "G' < 20 W/m^2" gives units to the dimensionless G'; it should read "G < 20 W/m^2" (that is, G' < 0.02).
# WORDING: "\log" does not name its base; it should be written "\ln", the natural logarithm used by Huld et al.
