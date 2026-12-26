import numpy as np
import pytest

from gstools.covmodel.models import Gaussian

# Documented standard rescale factor: s = sqrt(pi) / 2 = 1.7724538509 / 2
EXPECTED = 0.8862269254527580


def test_default_rescale_matches_documented_constant():
    model = Gaussian()
    # sqrt(pi) / 2 = 0.886226925452758
    assert model.default_rescale() == pytest.approx(EXPECTED, rel=1e-12)


def test_default_rescale_is_real_scalar():
    value = Gaussian().default_rescale()
    assert np.ndim(value) == 0
    assert np.isrealobj(value)
    assert np.isfinite(value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dim": 1},
        {"dim": 2},
        {"dim": 3},
        {"var": 4.0},
        {"len_scale": 12.5},
        {"nugget": 0.7},
        {"dim": 2, "len_scale": 3.0, "anis": 0.5, "angles": 0.3},
    ],
)
def test_default_rescale_is_independent_of_model_parameters(kwargs):
    # s = sqrt(pi) / 2 is a constant with no dependence on any parameter
    assert Gaussian(**kwargs).default_rescale() == pytest.approx(
        EXPECTED, rel=1e-12
    )


def test_default_rescale_unchanged_by_user_supplied_rescale():
    # the default factor stays sqrt(pi) / 2 even if another rescale is chosen
    model = Gaussian(rescale=2.0)
    assert model.default_rescale() == pytest.approx(EXPECTED, rel=1e-12)


@pytest.mark.parametrize("len_scale", [0.2, 1.0, 7.5])
def test_default_rescale_gives_integral_scale_equal_to_len_scale(len_scale):
    s = Gaussian(len_scale=len_scale).default_rescale()
    r = np.linspace(0.0, 10.0 * len_scale, 20001)
    rho = np.exp(-((s * r / len_scale) ** 2))
    integral = np.sum((rho[1:] + rho[:-1]) * np.diff(r)) / 2.0
    # int_0^inf exp(-(s r / l)^2) dr = l * sqrt(pi) / (2 s) = l
    assert integral == pytest.approx(len_scale, rel=1e-8)


@pytest.mark.parametrize("len_scale", [0.2, 1.0, 7.5])
def test_model_integral_scale_equals_len_scale_with_default_rescale(len_scale):
    model = Gaussian(len_scale=len_scale)
    # l * sqrt(pi) / (2 * sqrt(pi) / 2) = l
    assert model.calc_integral_scale() == pytest.approx(len_scale, rel=1e-6)
