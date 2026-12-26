import numpy as np
import pytest

from gstools.covmodel.base import CovModel, SumModel


class AnalyticGau(CovModel):
    """Gaussian correlation with a closed-form spectral density."""

    def cor(self, h):
        return np.exp(-(h**2))

    def spectral_density(self, k):
        # Fourier transform of exp(-(r/l)^2) in d dimensions:
        # (l / (2 sqrt(pi)))^d * exp(-(k l / 2)^2)
        l = self.len_rescaled
        return (l / (2 * np.sqrt(np.pi))) ** self.dim * np.exp(
            -((k * l / 2) ** 2)
        )


class NumericExp(CovModel):
    """Exponential correlation without an analytical spectral density."""

    def cor(self, h):
        return np.exp(-h)


class NumericGau(CovModel):
    """Gaussian correlation without an analytical spectral density."""

    def cor(self, h):
        return np.exp(-(h**2))


def test_single_analytic_model():
    model = SumModel(AnalyticGau(dim=3, var=2.0, len_scale=3.0))
    # only component is analytical -> no transform needed -> False
    assert not model.needs_fourier_transform


def test_single_numeric_model():
    model = SumModel(NumericExp(dim=3, var=2.0, len_scale=3.0))
    # only component lacks an analytical density -> True
    assert model.needs_fourier_transform


def test_all_analytic_models():
    model = SumModel(
        AnalyticGau(dim=2, var=1.0, len_scale=2.0),
        AnalyticGau(dim=2, var=3.0, len_scale=5.0),
    )
    # analytical + analytical = analytical sum -> False
    assert not model.needs_fourier_transform


def test_all_numeric_models():
    model = SumModel(
        NumericExp(dim=2, var=1.0, len_scale=2.0),
        NumericGau(dim=2, var=3.0, len_scale=5.0),
    )
    # neither component is analytical -> True
    assert model.needs_fourier_transform


@pytest.mark.parametrize(
    "classes",
    [
        (AnalyticGau, NumericExp),
        (NumericExp, AnalyticGau),
        (AnalyticGau, NumericExp, AnalyticGau),
        (AnalyticGau, AnalyticGau, NumericExp),
    ],
)
def test_one_numeric_component_in_any_position(classes):
    model = SumModel(*[cls(dim=3) for cls in classes])
    # one term of the sum has no closed form -> whole sum has none -> True
    assert model.needs_fourier_transform


def test_models_given_as_classes_analytic():
    model = SumModel(AnalyticGau, AnalyticGau, dim=2)
    # both analytical -> False
    assert not model.needs_fourier_transform


def test_models_given_as_classes_mixed():
    model = SumModel(AnalyticGau, NumericExp, dim=2)
    # one of two not analytical -> True
    assert model.needs_fourier_transform


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_result_independent_of_dimension(dim):
    analytic = SumModel(AnalyticGau, AnalyticGau, dim=dim)
    mixed = SumModel(AnalyticGau, NumericExp, dim=dim)
    # availability of a closed form: all analytical -> False
    assert not analytic.needs_fourier_transform
    # one not analytical -> True
    assert mixed.needs_fourier_transform


def test_result_unchanged_by_parameter_updates():
    model = SumModel(AnalyticGau, NumericExp, dim=3)
    model.var = 5.0
    model.len_scale = 7.0
    model.nugget = 0.5
    # parameters do not add a closed form to NumericExp -> still True
    assert model.needs_fourier_transform


def test_nested_sum_with_numeric_component():
    inner = SumModel(AnalyticGau(dim=3), NumericExp(dim=3))
    model = SumModel(inner, AnalyticGau(dim=3))
    # NumericExp is still a term of the total sum -> True
    assert model.needs_fourier_transform


def test_nested_sum_all_analytic():
    inner = SumModel(AnalyticGau(dim=3), AnalyticGau(dim=3))
    model = SumModel(inner, AnalyticGau(dim=3))
    # all three terms analytical -> False
    assert not model.needs_fourier_transform


# LOOKS WRONG: "length scale of the sum model is the variance-weighted sum" of sub length scales, I would expect the weights to be var_i / var (a weighted mean), because a sum weighted by raw variances would scale with the total variance and have the wrong units.
# LOOKS WRONG: **opt_arg is said to cover "length_scale_<i>" and "length_scales", I would expect "len_scale_<i>" and "len_scales", because the constructor parameters are named len_scales and len_scale.
# LOOKS WRONG: anis_bounds is documented as "Bounds for the nugget", I would expect bounds for the anisotropy ratios, because nugget_bounds already covers the nugget.
