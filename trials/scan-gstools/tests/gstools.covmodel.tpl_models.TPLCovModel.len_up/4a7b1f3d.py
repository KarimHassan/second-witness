import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLCovModel


@pytest.mark.parametrize(
    "len_low, len_scale, expected",
    [
        (0.0, 1.0, 1.0),  # 0 + 1 = 1
        (2.0, 3.0, 5.0),  # 2 + 3 = 5
        (0.25, 0.5, 0.75),  # 0.25 + 0.5 = 0.75
        (10.0, 0.1, 10.1),  # 10 + 0.1 = 10.1
        (1e-3, 1e3, 1000.001),  # 0.001 + 1000 = 1000.001
    ],
)
def test_len_up_is_sum_of_len_low_and_len_scale(len_low, len_scale, expected):
    model = TPLCovModel(len_low=len_low, len_scale=len_scale)
    assert np.isclose(model.len_up, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_len_up_same_in_each_dimension(dim):
    model = TPLCovModel(dim=dim, len_low=1.5, len_scale=4.0)
    # 1.5 + 4 = 5.5
    assert np.isclose(model.len_up, 5.5)


def test_len_up_independent_of_variance_and_nugget():
    model = TPLCovModel(var=7.0, nugget=2.0, len_low=1.0, len_scale=2.0)
    # 1 + 2 = 3
    assert np.isclose(model.len_up, 3.0)


def test_len_up_is_not_rescaled():
    model = TPLCovModel(len_low=2.0, len_scale=6.0, rescale=4.0)
    # 2 + 6 = 8; the rescale factor does not appear in the formula
    assert np.isclose(model.len_up, 8.0)


def test_len_up_uses_main_length_scale_when_anisotropic():
    model = TPLCovModel(dim=3, len_low=1.0, len_scale=[4.0, 2.0, 1.0])
    # main length scale is 4, so 1 + 4 = 5
    assert np.isclose(model.len_up, 5.0)


def test_len_up_follows_changed_len_scale():
    model = TPLCovModel(len_low=2.0, len_scale=3.0)
    model.len_scale = 9.0
    # 2 + 9 = 11
    assert np.isclose(model.len_up, 11.0)


def test_len_up_follows_changed_len_low():
    model = TPLCovModel(len_low=2.0, len_scale=3.0)
    model.len_low = 7.0
    # 7 + 3 = 10
    assert np.isclose(model.len_up, 10.0)


def test_len_up_with_integral_scale_uses_resulting_len_scale():
    model = TPLCovModel(len_low=1.0, integral_scale=5.0)
    # len_up = len_low + len_scale = 1 + (len_scale derived from integral_scale)
    assert np.isclose(model.len_up, 1.0 + model.len_scale)
