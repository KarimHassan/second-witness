import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class NumericalCor(CovModel):
    """Gaussian-shaped model without an analytical spectral density."""

    def cor(self, h):
        return np.exp(-(h**2))


class NumericalCorrelation(CovModel):
    """Exponential model defined by its correlation only."""

    def correlation(self, r):
        return np.exp(-np.abs(r) / self.len_rescaled)


class NumericalCovariance(CovModel):
    """Exponential model defined by its covariance only."""

    def covariance(self, r):
        return self.var * np.exp(-np.abs(r) / self.len_rescaled)


class NumericalVariogram(CovModel):
    """Exponential model defined by its variogram only."""

    def variogram(self, r):
        return (
            self.var * (1.0 - np.exp(-np.abs(r) / self.len_rescaled))
            + self.nugget
        )


class AnalyticalGau(NumericalCor):
    """Gaussian-shaped model with an analytical spectral density."""

    def spectral_density(self, k):
        # Fourier transform of exp(-(r/l)^2) in dim dimensions:
        # (l / (2 sqrt(pi)))^dim * exp(-(k l / 2)^2)
        length = self.len_rescaled
        return (length / (2.0 * np.sqrt(np.pi))) ** self.dim * np.exp(
            -((k * length / 2.0) ** 2)
        )


class InheritedAnalyticalGau(AnalyticalGau):
    """Inherits the analytical spectral density from its parent."""


NUMERICAL = [
    NumericalCor,
    NumericalCorrelation,
    NumericalCovariance,
    NumericalVariogram,
]
ANALYTICAL = [AnalyticalGau, InheritedAnalyticalGau]


@pytest.mark.parametrize("cls", NUMERICAL)
def test_needs_transform_without_analytical_spectral_density(cls):
    model = cls(dim=2)
    # no spectral density implemented -> transform needed -> True
    assert model.needs_fourier_transform == True  # noqa: E712


@pytest.mark.parametrize("cls", ANALYTICAL)
def test_no_transform_with_analytical_spectral_density(cls):
    model = cls(dim=2)
    # spectral density implemented (directly or inherited) -> False
    assert model.needs_fourier_transform == False  # noqa: E712


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize(
    "cls, expected", [(NumericalCor, True), (AnalyticalGau, False)]
)
def test_flag_independent_of_dimension(cls, expected, dim):
    model = cls(dim=dim)
    # depends only on whether spectral_density is implemented
    assert model.needs_fourier_transform == expected


@pytest.mark.parametrize(
    "cls, expected", [(NumericalCor, True), (AnalyticalGau, False)]
)
def test_flag_independent_of_parameters(cls, expected):
    model = cls(dim=3, var=2.5, len_scale=[4.0, 2.0, 1.0], nugget=0.3)
    # parameters do not add or remove an analytical spectral density
    assert model.needs_fourier_transform == expected


@pytest.mark.parametrize(
    "cls, expected", [(NumericalCor, True), (AnalyticalGau, False)]
)
def test_flag_unchanged_after_spectral_density_evaluation(cls, expected):
    model = cls(dim=3)
    model.spectral_density(np.array([0.5, 1.0, 2.0]))
    # evaluating the density does not change what the class implements
    assert model.needs_fourier_transform == expected


def test_flag_not_shared_between_classes():
    analytical = AnalyticalGau(dim=2)
    numerical = NumericalCor(dim=2)
    # analytical -> False, numerical -> True, in either access order
    assert analytical.needs_fourier_transform == False  # noqa: E712
    assert numerical.needs_fourier_transform == True  # noqa: E712
    assert analytical.needs_fourier_transform == False  # noqa: E712


# NOT SETTLED: whether overriding only `spectrum` or `spectral_rad_pdf`, not `spectral_density`, counts as an analytical spectral density; should the flag be True or False then?
