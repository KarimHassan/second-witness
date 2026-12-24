# generated: astra / code-visible / ross-noct
import numpy as np
import pytest

from pvlib.temperature import ross


@pytest.mark.parametrize("noct", [35.0, 42.5, 45.0, 50.0, 60.0])
def test_noct_at_nominal_operating_conditions(noct):
    assert ross(800.0, 20.0, noct=noct) == pytest.approx(noct)


@pytest.mark.parametrize(
    "poa_global, temp_air, noct, expected",
    [
        (0.0, 25.0, 45.0, 25.0),
        (200.0, -10.0, 44.0, -4.0),
        (400.0, 15.0, 45.0, 27.5),
        (600.0, 30.0, 48.0, 51.0),
        (800.0, 10.0, 45.0, 35.0),
        (1000.0, 25.0, 45.0, 56.25),
        (1200.0, 35.0, 50.0, 80.0),
        (1000.0, 25.0, 20.0, 25.0),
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
def test_representative_mounting_coefficients(k, expected):
    assert ross(1000.0, 25.0, k=k) == pytest.approx(expected)


@pytest.mark.parametrize(
    "poa_global, temp_air, k, expected",
    [
        (0.0, -5.0, 0.0342, -5.0),
        (250.0, -10.0, 0.0208, -4.8),
        (400.0, 15.0, 0.026, 25.4),
        (800.0, 20.0, 0.03125, 45.0),
        (1200.0, 35.0, 0.0455, 89.6),
        (1000.0, 25.0, 0.0, 25.0),
    ],
)
def test_coefficient_cell_temperature(poa_global, temp_air, k, expected):
    assert ross(poa_global, temp_air, k=k) == pytest.approx(expected)


@pytest.mark.parametrize(
    "noct, k",
    [
        (36.0, 0.0200),
        (40.8, 0.0260),
        (45.0, 0.03125),
        (47.36, 0.0342),
        (56.4, 0.0455),
    ],
)
def test_equivalent_noct_and_coefficient(noct, k):
    irradiance = np.array([0.0, 100.0, 400.0, 800.0, 1000.0, 1250.0])
    ambient = np.array([-10.0, 0.0, 12.5, 20.0, 30.0, 40.0])
    np.testing.assert_allclose(
        ross(irradiance, ambient, noct=noct),
        ross(irradiance, ambient, k=k),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("parameters", [{"noct": 44.0}, {"k": 0.03}])
def test_vectorized_irradiance_and_ambient_temperature(parameters):
    irradiance = np.array([0, 200, 400, 800, 1000])
    ambient = np.array([-5, 0, 15, 20, 35])
    expected = np.array([-5.0, 6.0, 27.0, 44.0, 65.0])
    result = ross(irradiance, ambient, **parameters)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("parameters", [{"noct": 40.0}, {"k": 0.025}])
def test_broadcast_irradiance_and_ambient_temperature(parameters):
    irradiance = np.array([[0.0], [400.0], [800.0]])
    ambient = np.array([-5.0, 20.0, 30.0])
    expected = np.array([
        [-5.0, 20.0, 30.0],
        [5.0, 30.0, 40.0],
        [15.0, 40.0, 50.0],
    ])
    result = ross(irradiance, ambient, **parameters)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "parameters",
    [
        {"noct": np.array([36.0, 40.0, 44.0, 48.0])},
        {"k": np.array([0.02, 0.025, 0.03, 0.035])},
    ],
)
def test_array_of_model_parameters(parameters):
    result = ross(600.0, 15.0, **parameters)
    expected = np.array([27.0, 30.0, 33.0, 36.0])
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("parameters", [{"noct": 44.0}, {"k": 0.03}])
def test_missing_measurements_propagate_elementwise(parameters):
    irradiance = np.array([0.0, np.nan, 400.0, 800.0])
    ambient = np.array([10.0, 20.0, np.nan, 25.0])
    expected = np.array([10.0, np.nan, np.nan, 49.0])
    result = ross(irradiance, ambient, **parameters)
    np.testing.assert_allclose(result, expected, equal_nan=True)


def test_requires_model_parameter():
    with pytest.raises(ValueError):
        ross(800.0, 20.0)


@pytest.mark.parametrize("noct, k", [(45.0, 0.03125), (45.0, 0.0)])
def test_rejects_both_model_parameters(noct, k):
    with pytest.raises(ValueError):
        ross(800.0, 20.0, noct=noct, k=k)
