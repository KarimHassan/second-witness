# generated: astra / undocumented / ross-noct
import numpy as np
import pytest

from pvlib.temperature import ross


@pytest.mark.parametrize(
    "poa_global, temp_air, noct, expected",
    [
        (0, 25, 45, 25),
        (1000, 20, 45, 45),
        (800, 20, 45, 40),
        (500, 30, 50, 45),
        (1000, -10, 40, 10),
        (1200, 35, 45, 65),
        (750, 15, 20, 15),
        (400, 10, 15, 8),
        (625, 12.5, 42.5, 26.5625),
    ],
)
def test_ross_noct(poa_global, temp_air, noct, expected):
    result = ross(poa_global, temp_air, noct=noct)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "poa_global, temp_air, k, expected",
    [
        (0, 25, 0.025, 25),
        (1000, 20, 0.025, 45),
        (800, 20, 0.025, 40),
        (500, 30, 0.030, 45),
        (1000, -10, 0.020, 10),
        (1200, 35, 0.025, 65),
        (750, 15, 0.0, 15),
        (400, 10, -0.005, 8),
        (625, 12.5, 0.0225, 26.5625),
    ],
)
def test_ross_k(poa_global, temp_air, k, expected):
    result = ross(poa_global, temp_air, k=k)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("parameters", [{"noct": 45}, {"k": 0.025}])
def test_ross_array_inputs(parameters):
    poa_global = np.array([0, 200, 400, 600, 800, 1000])
    temp_air = np.array([-5, 0, 10, 15, 25, 30])
    expected = np.array([-5, 5, 20, 30, 45, 55])

    result = ross(poa_global, temp_air, **parameters)

    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("parameters", [{"noct": 48}, {"k": 0.028}])
def test_ross_array_irradiance_scalar_temperature(parameters):
    poa_global = np.array([0, 125, 250, 500, 1000])
    expected = np.array([18.5, 22.0, 25.5, 32.5, 46.5])

    result = ross(poa_global, 18.5, **parameters)

    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("parameters", [{"noct": 50}, {"k": 0.030}])
def test_ross_scalar_irradiance_array_temperature(parameters):
    temp_air = np.array([-20, -5, 0, 15, 32.5])
    expected = np.array([4, 19, 24, 39, 56.5])

    result = ross(800, temp_air, **parameters)

    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("parameters", [{"noct": 45}, {"k": 0.025}])
def test_ross_broadcasting(parameters):
    poa_global = np.array([[0], [400], [1000]])
    temp_air = np.array([-5, 10, 25])
    expected = np.array([
        [-5, 10, 25],
        [5, 20, 35],
        [20, 35, 50],
    ])

    result = ross(poa_global, temp_air, **parameters)

    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "parameters",
    [
        {"noct": np.array([20, 35, 45, 50])},
        {"k": np.array([0.0, 0.015, 0.025, 0.030])},
    ],
)
def test_ross_array_coefficients(parameters):
    expected = np.array([20, 32, 40, 44])

    result = ross(800, 20, **parameters)

    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("parameters", [{"noct": 45}, {"k": 0.025}])
def test_ross_nan_propagation(parameters):
    poa_global = np.array([800, np.nan, 400, 0])
    temp_air = np.array([20, 15, np.nan, 10])
    expected = np.array([40, np.nan, np.nan, 10])

    result = ross(poa_global, temp_air, **parameters)

    np.testing.assert_allclose(result, expected, equal_nan=True)


def test_ross_missing_parameters():
    with pytest.raises(ValueError, match="Either noct or k is required"):
        ross(800, 20)


@pytest.mark.parametrize("noct, k", [(45, 0.025), (20, 0.0), (0, 0.0)])
def test_ross_mutually_exclusive_parameters(noct, k):
    with pytest.raises(ValueError, match="Provide only one of noct or k"):
        ross(800, 20, noct=noct, k=k)
