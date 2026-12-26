import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Exponential(CovModel):
    """Exponential correlation: cor(h) = exp(-h)."""

    def cor(self, h):
        return np.exp(-np.abs(h))


class Gaussian(CovModel):
    """Gaussian correlation: cor(h) = exp(-h^2)."""

    def cor(self, h):
        return np.exp(-(np.asarray(h) ** 2))


def test_zero_distance_gives_unit_correlation():
    model = Exponential(latlon=True, len_scale=0.7)
    # chord = 2*sin(0/2) = 0, so exp(-0/0.7) = 1
    assert model.cor_yadrenko(0.0) == pytest.approx(1.0)


def test_antipodal_points_use_chord_of_length_two():
    model = Exponential(latlon=True, len_scale=1.0)
    # chord = 2*sin(pi/2) = 2, so exp(-2/1) = exp(-2)
    assert model.cor_yadrenko(np.pi) == pytest.approx(np.exp(-2.0))


def test_sixty_degrees_uses_chord_of_length_one():
    model = Exponential(latlon=True, len_scale=0.5)
    # chord = 2*sin(pi/6) = 1, so exp(-1/0.5) = exp(-2)
    assert model.cor_yadrenko(np.pi / 3) == pytest.approx(np.exp(-2.0))


def test_right_angle_uses_chord_of_length_sqrt_two():
    model = Exponential(latlon=True, len_scale=2.0)
    # chord = 2*sin(pi/4) = sqrt(2), so exp(-sqrt(2)/2)
    expected = np.exp(-np.sqrt(2.0) / 2.0)
    assert model.cor_yadrenko(np.pi / 2) == pytest.approx(expected)


def test_gaussian_model_uses_chordal_distance():
    model = Gaussian(latlon=True, len_scale=2.0)
    # chord = 2*sin(pi/2) = 2, h = 2/2 = 1, so exp(-1^2) = exp(-1)
    assert model.cor_yadrenko(np.pi) == pytest.approx(np.exp(-1.0))


def test_array_input_is_evaluated_elementwise():
    model = Exponential(latlon=True, len_scale=1.0)
    zeta = np.array([0.0, np.pi / 3, np.pi / 2, np.pi])
    # chords: 0, 1, sqrt(2), 2; correlation = exp(-chord/1)
    expected = np.exp(-np.array([0.0, 1.0, np.sqrt(2.0), 2.0]))
    result = model.cor_yadrenko(zeta)
    assert np.shape(result) == (4,)
    np.testing.assert_allclose(result, expected)


def test_correlation_does_not_depend_on_variance_or_nugget():
    model = Exponential(latlon=True, len_scale=1.0, var=4.0, nugget=0.5)
    # chord = 2*sin(pi/6) = 1, so exp(-1); var and nugget do not enter
    assert model.cor_yadrenko(np.pi / 3) == pytest.approx(np.exp(-1.0))


def test_rescale_divides_length_scale():
    model = Exponential(latlon=True, len_scale=1.0, rescale=2.0)
    # rescaled length = 1/2, chord = 1, so exp(-1/0.5) = exp(-2)
    assert model.cor_yadrenko(np.pi / 3) == pytest.approx(np.exp(-2.0))


def test_small_distance_matches_chord_formula():
    model = Exponential(latlon=True, len_scale=0.01)
    zeta = 0.02
    # chord = 2*sin(0.02/2) = 2*sin(0.01), so exp(-2*sin(0.01)/0.01)
    expected = np.exp(-2.0 * np.sin(0.01) / 0.01)
    assert model.cor_yadrenko(zeta) == pytest.approx(expected, rel=1e-10)


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", since `nugget_bounds` already covers the nugget.

# NOT SETTLED: The unit of `zeta` when `geo_scale` is not 1 is unstated: should it be in radians, or in the same unit as `len_scale` (e.g. km with KM_SCALE)?
