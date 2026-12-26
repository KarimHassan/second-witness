import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exp(CovModel):
    def cor(self, h):
        return np.exp(-h)


class Gau(CovModel):
    def cor(self, h):
        return np.exp(-(h**2))


@pytest.mark.parametrize(
    "zeta, expected",
    [
        # chord = 2*sin(pi/6) = 1; 2*(1-exp(-1)) + 0.5 = 1.7642411
        (np.pi / 3, 2.0 * (1.0 - np.exp(-1.0)) + 0.5),
        # chord = 2*sin(pi/4) = sqrt(2); 2*(1-exp(-1.4142136)) + 0.5 = 2.0137665
        (np.pi / 2, 2.0 * (1.0 - np.exp(-np.sqrt(2.0))) + 0.5),
        # chord = 2*sin(pi/2) = 2; 2*(1-exp(-2)) + 0.5 = 2.2293294
        (np.pi, 2.0 * (1.0 - np.exp(-2.0)) + 0.5),
    ],
)
def test_vario_yadrenko_uses_chordal_distance(zeta, expected):
    model = Exp(latlon=True, var=2.0, len_scale=1.0, nugget=0.5)
    assert model.vario_yadrenko(zeta) == pytest.approx(expected, rel=1e-10)


def test_vario_yadrenko_array_input():
    model = Exp(latlon=True)
    zeta = np.array([np.pi / 3, np.pi / 2, np.pi])
    # chords: [1, sqrt(2), 2]; gamma = 1 - exp(-chord)
    # = [0.6321206, 0.7568833, 0.8646647]
    expected = 1.0 - np.exp(-np.array([1.0, np.sqrt(2.0), 2.0]))
    result = model.vario_yadrenko(zeta)
    assert np.shape(result) == (3,)
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_vario_yadrenko_len_scale():
    model = Exp(latlon=True, len_scale=2.0)
    # chord = 1; h = 1/2; 1 - exp(-0.5) = 0.3934693
    expected = 1.0 - np.exp(-0.5)
    assert model.vario_yadrenko(np.pi / 3) == pytest.approx(expected, rel=1e-10)


def test_vario_yadrenko_rescale():
    model = Exp(latlon=True, len_scale=1.0, rescale=2.0)
    # rescaled length = 1/2; chord = 1; h = 2; 1 - exp(-2) = 0.8646647
    expected = 1.0 - np.exp(-2.0)
    assert model.vario_yadrenko(np.pi / 3) == pytest.approx(expected, rel=1e-10)


def test_vario_yadrenko_other_correlation():
    model = Gau(latlon=True, var=3.0)
    # chord = 2; 3*(1 - exp(-4)) = 2.9450531
    expected = 3.0 * (1.0 - np.exp(-4.0))
    assert model.vario_yadrenko(np.pi) == pytest.approx(expected, rel=1e-10)


def test_vario_yadrenko_ignores_anisotropy_and_rotation():
    model = Exp(latlon=True, anis=[0.2, 0.3], angles=[0.4, 0.5, 0.6])
    # anisotropy is disabled for latlon; chord = 1; 1 - exp(-1) = 0.6321206
    expected = 1.0 - np.exp(-1.0)
    assert model.vario_yadrenko(np.pi / 3) == pytest.approx(expected, rel=1e-10)


def test_vario_yadrenko_complements_cov_yadrenko():
    model = Exp(latlon=True, var=2.0, len_scale=0.7, nugget=0.3)
    zeta = np.array([0.1, 1.0, 2.5])
    # for distances > 0: variogram = sill - covariance, sill = 2 + 0.3 = 2.3
    np.testing.assert_allclose(
        model.vario_yadrenko(zeta), 2.3 - model.cov_yadrenko(zeta), rtol=1e-10
    )


# LOOKS WRONG: the `latlon` text replaces r by 2*sin(alpha/2) while allowing any `geo_scale`; I would expect 2*geo_scale*sin(alpha/(2*geo_scale)) for alpha in geo_scale units, since the stated form holds only on a unit sphere.
# NOT SETTLED: the unit of `zeta` when `geo_scale` is not 1 is not stated; is it given in radians or in the same units as `len_scale` (e.g. km or degrees)?
