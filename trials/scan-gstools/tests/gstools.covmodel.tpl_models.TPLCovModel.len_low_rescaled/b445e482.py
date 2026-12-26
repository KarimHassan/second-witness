import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLCovModel


@pytest.mark.parametrize(
    "len_low, rescale, expected",
    [
        (2.0, 1.0, 2.0),  # 2 / 1 = 2
        (3.0, 2.0, 1.5),  # 3 / 2 = 1.5
        (3.0, 0.5, 6.0),  # 3 / 0.5 = 6
        (0.25, 4.0, 0.0625),  # 0.25 / 4 = 0.0625
        (10.0, 3.0, 3.3333333333333335),  # 10 / 3 = 3.333...
        (1.0e-6, 2.0, 5.0e-7),  # 1e-6 / 2 = 5e-7
        (5.0e5, 0.1, 5.0e6),  # 5e5 / 0.1 = 5e6
    ],
)
def test_len_low_rescaled_is_len_low_over_rescale(len_low, rescale, expected):
    model = TPLCovModel(len_low=len_low, rescale=rescale)
    assert model.len_low_rescaled == pytest.approx(expected, rel=1e-12, abs=0)


def test_len_low_rescaled_zero_lower_truncation():
    model = TPLCovModel(len_low=0.0, rescale=2.0)
    # 0 / 2 = 0
    assert model.len_low_rescaled == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("len_scale", [0.1, 1.0, 50.0])
def test_len_low_rescaled_independent_of_len_scale(len_scale):
    model = TPLCovModel(len_scale=len_scale, len_low=3.0, rescale=2.0)
    # 3 / 2 = 1.5, len_scale does not enter
    assert model.len_low_rescaled == pytest.approx(1.5)


@pytest.mark.parametrize("var", [0.5, 1.0, 7.0])
def test_len_low_rescaled_independent_of_var(var):
    model = TPLCovModel(var=var, len_low=3.0, rescale=2.0)
    # 3 / 2 = 1.5, var does not enter
    assert model.len_low_rescaled == pytest.approx(1.5)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_len_low_rescaled_independent_of_dim(dim):
    model = TPLCovModel(dim=dim, len_low=3.0, rescale=2.0)
    # 3 / 2 = 1.5, dim does not enter
    assert model.len_low_rescaled == pytest.approx(1.5)


def test_len_low_rescaled_uses_main_direction_with_anisotropy():
    model = TPLCovModel(
        dim=3, len_scale=[10.0, 5.0, 2.0], len_low=4.0, rescale=8.0
    )
    # 4 / 8 = 0.5, a scalar unaffected by anisotropy ratios
    assert np.isscalar(model.len_low_rescaled)
    assert model.len_low_rescaled == pytest.approx(0.5)


def test_len_low_rescaled_follows_updated_len_low():
    model = TPLCovModel(len_low=2.0, rescale=4.0)
    # 2 / 4 = 0.5
    assert model.len_low_rescaled == pytest.approx(0.5)
    model.len_low = 10.0
    # 10 / 4 = 2.5
    assert model.len_low_rescaled == pytest.approx(2.5)
