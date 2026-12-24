import numpy as np
import pytest

from pvlib.pvsystem import sapm_effective_irradiance


def make_module(**overrides):
    module = {
        "A0": 0.9, "A1": 0.1, "A2": -0.03, "A3": 0.004, "A4": -0.0002,
        "B0": 1.0, "B1": -2e-3, "B2": 1e-4, "B3": -2e-6, "B4": 2e-8,
        "B5": -1e-10,
        "FD": 0.8,
    }
    module.update(overrides)
    return module


def test_normal_incidence_airmass_one():
    # f1 = 0.9 + 0.1 - 0.03 + 0.004 - 0.0002 = 0.9738; f2(0) = 1
    # Ee = 0.9738 * (800*1 + 0.8*100) = 0.9738 * 880 = 856.944
    result = sapm_effective_irradiance(800.0, 100.0, 1.0, 0.0, make_module())
    assert result == pytest.approx(856.944)


def test_aoi_30_airmass_two():
    # f1 = 0.9 + 0.2 - 0.12 + 0.032 - 0.0032 = 1.0088
    # f2 = 1 - 0.06 + 0.09 - 0.054 + 0.0162 - 0.00243 = 0.98977
    # Ee = 1.0088 * (800*0.98977 + 0.8*100) = 1.0088 * 871.816 = 879.4879808
    result = sapm_effective_irradiance(800.0, 100.0, 2.0, 30.0, make_module())
    assert result == pytest.approx(879.4879808)


def test_aoi_60_airmass_three():
    # f1 = 0.9 + 0.3 - 0.27 + 0.108 - 0.0162 = 1.0218
    # f2 = 1 - 0.12 + 0.36 - 0.432 + 0.2592 - 0.07776 = 0.98944
    # Ee = 1.0218 * (500*0.98944 + 0.8*200) = 1.0218 * 654.72 = 668.992896
    result = sapm_effective_irradiance(500.0, 200.0, 3.0, 60.0, make_module())
    assert result == pytest.approx(668.992896)


def test_direct_only():
    # f1(1) = 0.9738
    # f2(10) = 1 - 0.02 + 0.01 - 0.002 + 0.0002 - 0.00001 = 0.98819
    # Ee = 0.9738 * 1000 * 0.98819 = 962.299422
    result = sapm_effective_irradiance(1000.0, 0.0, 1.0, 10.0, make_module())
    assert result == pytest.approx(962.299422)


def test_diffuse_only_is_not_scaled_by_aoi_loss():
    # f1(2) = 1.0088; Ee = 1.0088 * 0.8 * 300 = 242.112
    result = sapm_effective_irradiance(0.0, 300.0, 2.0, 30.0, make_module())
    assert result == pytest.approx(242.112)


def test_zero_irradiance_gives_zero():
    # Ee = f1 * (0*f2 + 0.8*0) = 0
    result = sapm_effective_irradiance(0.0, 0.0, 2.0, 30.0, make_module())
    assert result == pytest.approx(0.0)


def test_unit_polynomials_reduce_to_direct_plus_fd_diffuse():
    module = make_module(A0=1.0, A1=0.0, A2=0.0, A3=0.0, A4=0.0,
                         B0=1.0, B1=0.0, B2=0.0, B3=0.0, B4=0.0, B5=0.0,
                         FD=0.5)
    # Ee = 1 * (600*1 + 0.5*150) = 675
    result = sapm_effective_irradiance(600.0, 150.0, 1.5, 45.0, module)
    assert result == pytest.approx(675.0)


def test_array_inputs_are_evaluated_elementwise():
    result = sapm_effective_irradiance(
        np.array([800.0, 800.0, 500.0]),
        np.array([100.0, 100.0, 200.0]),
        np.array([1.0, 2.0, 3.0]),
        np.array([0.0, 30.0, 60.0]),
        make_module(),
    )
    # 0.9738 * 880 = 856.944
    # 1.0088 * 871.816 = 879.4879808
    # 1.0218 * 654.72 = 668.992896
    expected = np.array([856.944, 879.4879808, 668.992896])
    np.testing.assert_allclose(result, expected, rtol=1e-9)

# NOT SETTLED: The docstring returns W/m2, but King et al. (SAND2004-3535) define Ee in suns, dividing by E0 = 1000 W/m2; is W/m2 intended (as tested here), and should the docs state this departure from the source?
# NOT SETTLED: The behaviour for aoi above 90 degrees (or below 0) is not stated; should the direct term be zero there, as I would expect, rather than the raw polynomial value?
# NOT SETTLED: The result when airmass_absolute is NaN (e.g. sun below the horizon) is not stated; should it be NaN, zero, or should f1 be zero while other inputs stay as given?
# NOT SETTLED: It is not stated whether negative values of f1 or f2, possible at high airmass or aoi, are clipped to zero; I would expect clipping, so should it be documented?
