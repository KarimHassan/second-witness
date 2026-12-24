# generated: astra / code-visible / ross-noct
import numpy as np
import pytest

from pvlib.temperature import ross


@pytest.mark.parametrize("noct", [35.0, 40.0, 45.0, 47.5, 50.0, 60.0])
def test_noct_reference_conditions(noct):
    assert ross(800.0, 20.0, noct=noct) == pytest.approx(noct)


@pytest.mark.parametrize(
    "poa_global, temp_air, noct, expected",
    [
        (400.0, 20.0, 45.0, 32.5),
        (1000.0, 25.0, 45.0, 56.25),
        (200.0, -10.0, 40.0, -5.0),
        (1200.0, 35.0, 50.0, 80.0),
        (800.0, 10.0, 48.0, 38.0),
        (750.0, 15.0, 20.0, 15.0),
    ],
)
def test_noct_cell_temperature(poa_global, temp_air, noct, expected):
    assert ross(poa_global, temp_air, noct=noct) == pytest.approx(expected)


@pytest.mark.parametrize(
    "k, expected",
    [
        (0.0200, 45.0),
        (0.0208, 45.8),
        (0.0260, 51.0),
        (0.0342, 59.2),
        (0.0455, 70.5),
        (0.0538, 78.8),
        (0.0563, 81.3),
    ],
)
def test_representative_ross_coefficients(k, expected):
    assert ross(1000.0, 25.0, k=k) == pytest.approx(expected)


@pytest.mark.parametrize("params", [{"noct": 45.0}, {"k": 0.0342}])
@pytest.mark.parametrize("temp_air", [-15.0, 0.0, 22.5, 40.0])
def test_zero_irradiance_returns_ambient_temperature(params, temp_air):
    assert ross(0.0, temp_air, **params) == pytest.approx(temp_air)


def test_zero_coefficient_returns_ambient_temperature():
    assert ross(1000.0, 23.5, k=0.0) == pytest.approx(23.5)


@pytest.mark.parametrize(
    "noct, k",
    [
        (36.0, 0.0200),
        (40.0, 0.0250),
        (45.0, 0.03125),
        (52.0, 0.0400),
    ],
)
def test_equivalent_noct_and_ross_coefficient(noct, k):
    poa_global = np.array([0.0, 100.0, 400.0, 800.0, 1000.0, 1200.0])
    temp_air = np.array([-5.0, 0.0, 12.0, 20.0, 25.0, 35.0])
    np.testing.assert_allclose(
        ross(poa_global, temp_air, noct=noct),
        ross(poa_global, temp_air, k=k),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("params", [{"noct": 40.0}, {"k": 0.025}])
def test_array_irradiance_and_ambient_temperature(params):
    poa_global = np.array([0, 200, 400, 800, 1000])
    temp_air = np.array([-10, -5, 10, 20, 30])
    expected = np.array([-10.0, 0.0, 20.0, 40.0, 55.0])
    actual = ross(poa_global, temp_air, **params)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("params", [{"noct": 44.0}, {"k": 0.03}])
def test_irradiance_array_with_scalar_ambient_temperature(params):
    poa_global = np.array([0.0, 250.0, 500.0, 800.0, 1000.0])
    expected = np.array([15.0, 22.5, 30.0, 39.0, 45.0])
    actual = ross(poa_global, 15.0, **params)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("params", [{"noct": 45.0}, {"k": 0.03125}])
def test_nan_propagation(params):
    poa_global = np.array([800.0, np.nan, 400.0, 0.0])
    temp_air = np.array([20.0, 15.0, np.nan, 10.0])
    expected = np.array([45.0, np.nan, np.nan, 10.0])
    actual = ross(poa_global, temp_air, **params)
    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_missing_noct_and_k_raises_value_error():
    with pytest.raises(ValueError):
        ross(800.0, 20.0)


@pytest.mark.parametrize("k", [0.0, 0.03125])
def test_providing_both_noct_and_k_raises_value_error(k):
    with pytest.raises(ValueError):
        ross(800.0, 20.0, noct=45.0, k=k)
