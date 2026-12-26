import numpy as np
import pytest

from gstools.covmodel.models import Exponential

# The radial spectral distribution follows from cor = exp(-r / L), L = len_scale / rescale.
# Spectral density in n dimensions:
#   S(k) = L^n * Gamma((n+1)/2) / (pi * (1 + (k L)^2))^((n+1)/2)
# 1D: radial pdf = 2 S(k)        -> cdf = 2/pi * arctan(k L)
#                                -> ppf = tan(pi u / 2) / L
# 2D: radial pdf = 2 pi k S(k)   -> cdf = 1 - 1 / sqrt(1 + (k L)^2)
#                                -> ppf = sqrt(1 / (1 - u)^2 - 1) / L


@pytest.mark.parametrize(
    "u, expected",
    [
        (0.25, np.sqrt(2.0) - 1.0),  # tan(pi/8) = sqrt(2) - 1
        (1.0 / 3.0, 1.0 / np.sqrt(3.0)),  # tan(pi/6) = 1/sqrt(3)
        (0.5, 1.0),  # tan(pi/4) = 1
        (2.0 / 3.0, np.sqrt(3.0)),  # tan(pi/3) = sqrt(3)
        (0.75, np.sqrt(2.0) + 1.0),  # tan(3 pi/8) = sqrt(2) + 1
    ],
)
def test_ppf_1d_unit_length_scale(u, expected):
    model = Exponential(dim=1, len_scale=1.0)
    assert model.spectral_rad_ppf(u) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize(
    "u, expected",
    [
        (0.2, 0.75),  # sqrt(1/0.8^2 - 1) = sqrt(25/16 - 1) = 3/4
        (0.4, 4.0 / 3.0),  # sqrt(1/0.6^2 - 1) = sqrt(25/9 - 1) = 4/3
        (0.5, np.sqrt(3.0)),  # sqrt(1/0.5^2 - 1) = sqrt(3)
        (0.8, np.sqrt(24.0)),  # sqrt(1/0.2^2 - 1) = sqrt(24)
        (0.9, np.sqrt(99.0)),  # sqrt(1/0.1^2 - 1) = sqrt(99)
    ],
)
def test_ppf_2d_unit_length_scale(u, expected):
    model = Exponential(dim=2, len_scale=1.0)
    assert model.spectral_rad_ppf(u) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize(
    "dim, len_scale, expected",
    [
        (1, 2.0, 0.5),  # tan(pi/4) / 2
        (1, 0.25, 4.0),  # tan(pi/4) / 0.25
        (2, 2.0, np.sqrt(3.0) / 2.0),  # sqrt(3) / 2
        (2, 0.25, 4.0 * np.sqrt(3.0)),  # sqrt(3) / 0.25
    ],
)
def test_ppf_scales_inversely_with_length_scale(dim, len_scale, expected):
    model = Exponential(dim=dim, len_scale=len_scale)
    assert model.spectral_rad_ppf(0.5) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize(
    "dim, expected",
    [
        (1, 1.5),  # L = 2/3, tan(pi/4) / L = 3/2
        (2, 1.5 * np.sqrt(3.0)),  # sqrt(3) / L = 3 sqrt(3) / 2
    ],
)
def test_ppf_uses_rescale_factor(dim, expected):
    model = Exponential(dim=dim, len_scale=2.0, rescale=3.0)
    assert model.spectral_rad_ppf(0.5) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize(
    "dim, expected",
    [
        (1, 0.5),  # tan(pi/4) / 2
        (2, np.sqrt(3.0) / 2.0),  # sqrt(3) / 2
    ],
)
def test_ppf_independent_of_variance_and_nugget(dim, expected):
    model = Exponential(dim=dim, len_scale=2.0, var=7.0, nugget=3.0)
    assert model.spectral_rad_ppf(0.5) == pytest.approx(expected, rel=1e-10)


def test_ppf_2d_anisotropy_uses_main_length_scale():
    model = Exponential(dim=2, len_scale=2.0, anis=0.25)
    # radial spectrum of the isotropized model: sqrt(3) / 2
    assert model.spectral_rad_ppf(0.5) == pytest.approx(
        np.sqrt(3.0) / 2.0, rel=1e-10
    )


def test_ppf_1d_array_input():
    model = Exponential(dim=1, len_scale=2.0)
    u = np.array([0.0, 0.5, 2.0 / 3.0])
    # tan(0)/2 = 0, tan(pi/4)/2 = 0.5, tan(pi/3)/2 = sqrt(3)/2
    expected = np.array([0.0, 0.5, np.sqrt(3.0) / 2.0])
    result = model.spectral_rad_ppf(u)
    assert np.shape(result) == u.shape
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-14)


def test_ppf_2d_array_input():
    model = Exponential(dim=2, len_scale=2.0)
    u = np.array([0.0, 0.2, 0.5])
    # 0, (3/4)/2 = 0.375, sqrt(3)/2
    expected = np.array([0.0, 0.375, np.sqrt(3.0) / 2.0])
    result = model.spectral_rad_ppf(u)
    assert np.shape(result) == u.shape
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("dim", [1, 2])
def test_ppf_is_strictly_increasing_and_non_negative(dim):
    model = Exponential(dim=dim, len_scale=1.5)
    result = np.asarray(model.spectral_rad_ppf(np.linspace(0.0, 0.999, 200)))
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0.0)
    assert np.all(np.diff(result) > 0.0)


def test_ppf_1d_inverts_analytic_cdf():
    model = Exponential(dim=1, len_scale=3.0, rescale=2.0)
    u = np.linspace(0.01, 0.99, 50)
    k = np.asarray(model.spectral_rad_ppf(u))
    # L = 3/2, cdf = 2/pi * arctan(1.5 k)
    np.testing.assert_allclose(2.0 / np.pi * np.arctan(1.5 * k), u, rtol=1e-10)


def test_ppf_2d_inverts_analytic_cdf():
    model = Exponential(dim=2, len_scale=3.0, rescale=2.0)
    u = np.linspace(0.01, 0.99, 50)
    k = np.asarray(model.spectral_rad_ppf(u))
    # L = 3/2, cdf = 1 - 1 / sqrt(1 + (1.5 k)^2)
    cdf = 1.0 - 1.0 / np.sqrt(1.0 + (1.5 * k) ** 2)
    np.testing.assert_allclose(cdf, u, rtol=1e-9)


@pytest.mark.parametrize("dim", [1, 2])
def test_ppf_round_trip_with_model_cdf(dim):
    model = Exponential(dim=dim, len_scale=0.7)
    u = np.linspace(0.01, 0.99, 25)
    k = model.spectral_rad_ppf(u)
    np.testing.assert_allclose(model.spectral_rad_cdf(k), u, rtol=1e-9)


# LOOKS WRONG: "Not defined for 3D", I would expect "no closed form in 3D", because the 3D radial cdf 2/pi*(arctan(kL) - kL/(1+(kL)^2)) is strictly increasing and therefore has an inverse.
