import numpy as np
import pytest

from pvlib.pvsystem import sapm_effective_irradiance


MODULE = {
    "A0": 0.9, "A1": 0.1, "A2": -0.02, "A3": 0.003, "A4": -0.0002,
    "B0": 1.0, "B1": -0.002, "B2": 3e-4, "B3": -1e-5, "B4": 1e-7,
    "B5": -5e-10,
    "FD": 0.8,
}


def unit_module(**overrides):
    """f1 = 1, f2 = 1, fd = 1 unless overridden."""
    module = {f"A{i}": 0.0 for i in range(5)}
    module.update({f"B{i}": 0.0 for i in range(6)})
    module.update({"A0": 1.0, "B0": 1.0, "FD": 1.0})
    module.update(overrides)
    return module


def test_full_equation_am2_aoi30():
    # f1 = 0.9 + 0.2 - 0.08 + 0.024 - 0.0032 = 1.0408
    # f2 = 1 - 0.06 + 0.27 - 0.27 + 0.081 - 0.01215 = 1.00885
    # Ee = 1.0408 * (800*1.00885 + 0.8*100) = 1.0408 * 887.08 = 923.272864
    result = sapm_effective_irradiance(800.0, 100.0, 2.0, 30.0, MODULE)
    assert result == pytest.approx(923.272864, rel=1e-10)


def test_full_equation_am1p5_aoi60():
    # f1 = 0.9 + 0.15 - 0.045 + 0.010125 - 0.0010125 = 1.0141125
    # f2 = 1 - 0.12 + 1.08 - 2.16 + 1.296 - 0.3888 = 0.7072
    # Ee = 1.0141125 * (600*0.7072 + 0.8*150) = 1.0141125 * 544.32
    #    = 552.001716
    result = sapm_effective_irradiance(600.0, 150.0, 1.5, 60.0, MODULE)
    assert result == pytest.approx(552.001716, rel=1e-10)


def test_direct_only_normal_incidence():
    # f1(1) = 0.9 + 0.1 - 0.02 + 0.003 - 0.0002 = 0.9828; f2(0) = 1
    # Ee = 0.9828 * (1000*1 + 0.8*0) = 982.8
    result = sapm_effective_irradiance(1000.0, 0.0, 1.0, 0.0, MODULE)
    assert result == pytest.approx(982.8, rel=1e-10)


def test_diffuse_only_is_not_scaled_by_f2():
    # f1(2) = 1.0408
    # Ee = 1.0408 * (0 + 0.8*200) = 1.0408 * 160 = 166.528
    result = sapm_effective_irradiance(0.0, 200.0, 2.0, 60.0, MODULE)
    assert result == pytest.approx(166.528, rel=1e-10)


@pytest.mark.parametrize("i, expected", [
    (0, 500.0),   # 500 * 2**0
    (1, 1000.0),  # 500 * 2**1
    (2, 2000.0),  # 500 * 2**2
    (3, 4000.0),  # 500 * 2**3
    (4, 8000.0),  # 500 * 2**4
])
def test_each_airmass_coefficient_has_its_power(i, expected):
    module = unit_module(A0=0.0)
    module[f"A{i}"] = 1.0
    result = sapm_effective_irradiance(400.0, 100.0, 2.0, 0.0, module)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("i, expected", [
    (0, 110.0),   # 10 * 2**0 + 100
    (1, 120.0),   # 10 * 2**1 + 100
    (2, 140.0),   # 10 * 2**2 + 100
    (3, 180.0),   # 10 * 2**3 + 100
    (4, 260.0),   # 10 * 2**4 + 100
    (5, 420.0),   # 10 * 2**5 + 100
])
def test_each_aoi_coefficient_has_its_power_in_degrees(i, expected):
    module = unit_module(B0=0.0)
    module[f"B{i}"] = 1.0
    result = sapm_effective_irradiance(10.0, 100.0, 1.0, 2.0, module)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("fd, expected", [
    (0.0, 700.0),   # 700 + 0.0*200
    (0.5, 800.0),   # 700 + 0.5*200
    (1.0, 900.0),   # 700 + 1.0*200
])
def test_diffuse_fraction(fd, expected):
    module = unit_module(FD=fd)
    result = sapm_effective_irradiance(700.0, 200.0, 1.5, 20.0, module)
    assert result == pytest.approx(expected)


def test_array_inputs_are_elementwise():
    # first element:  923.272864 (see test_full_equation_am2_aoi30)
    # second element: 552.001716 (see test_full_equation_am1p5_aoi60)
    result = sapm_effective_irradiance(
        np.array([800.0, 600.0]), np.array([100.0, 150.0]),
        np.array([2.0, 1.5]), np.array([30.0, 60.0]), MODULE)
    np.testing.assert_allclose(result, [923.272864, 552.001716], rtol=1e-10)


# LOOKS WRONG: the docstring attributes Ee = f1*(Eb*f2 + fd*Ed) in W/m2 to SAND2004-3535, but I recall the report dividing by E0 = 1000 W/m2 (and including a soiling factor SF), giving Ee in "suns"; the docstring should state this departure, since passing W/m2 where suns are expected is a factor-of-1000 error.

# NOT SETTLED: the treatment of AOI above 90 degrees or of a negative f1 or f2 polynomial value is not stated; should the polynomial be used as is, or should the factor or beam term be set to zero?
