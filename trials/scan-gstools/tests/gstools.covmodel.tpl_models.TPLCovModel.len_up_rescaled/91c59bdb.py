import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLCovModel


def make(len_low, len_scale, rescale, **kwargs):
    # hurst is the power-law exponent of a truncated power law model.
    # It does not appear in the len_up_rescaled formula.
    kwargs.setdefault("hurst", 0.5)
    return TPLCovModel(
        len_low=len_low, len_scale=len_scale, rescale=rescale, **kwargs
    )


@pytest.mark.parametrize(
    "len_low, len_scale, rescale, expected",
    [
        (2.0, 3.0, 1.0, 5.0),  # (2 + 3) / 1 = 5
        (2.0, 3.0, 2.0, 2.5),  # (2 + 3) / 2 = 2.5
        (1.0, 4.0, 0.5, 10.0),  # (1 + 4) / 0.5 = 10
        (0.0, 6.0, 3.0, 2.0),  # (0 + 6) / 3 = 2
        (0.25, 0.5, 4.0, 0.1875),  # (0.25 + 0.5) / 4 = 0.1875
        (100.0, 900.0, 8.0, 125.0),  # (100 + 900) / 8 = 125
    ],
)
def test_len_up_rescaled_formula(len_low, len_scale, rescale, expected):
    model = make(len_low, len_scale, rescale)
    assert np.isclose(model.len_up_rescaled, expected)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_len_up_rescaled_independent_of_dim(dim):
    model = make(1.5, 4.5, 2.0, dim=dim)
    # (1.5 + 4.5) / 2 = 3
    assert np.isclose(model.len_up_rescaled, 3.0)


@pytest.mark.parametrize("var", [0.1, 1.0, 25.0])
def test_len_up_rescaled_independent_of_var(var):
    model = make(2.0, 8.0, 4.0, var=var)
    # (2 + 8) / 4 = 2.5
    assert np.isclose(model.len_up_rescaled, 2.5)


@pytest.mark.parametrize("hurst", [0.2, 0.5, 0.8])
def test_len_up_rescaled_independent_of_hurst(hurst):
    model = make(2.0, 8.0, 4.0, hurst=hurst)
    # (2 + 8) / 4 = 2.5
    assert np.isclose(model.len_up_rescaled, 2.5)


def test_len_up_rescaled_independent_of_nugget():
    model = make(1.0, 5.0, 3.0, nugget=0.7)
    # (1 + 5) / 3 = 2
    assert np.isclose(model.len_up_rescaled, 2.0)


def test_len_up_rescaled_uses_main_len_scale():
    model = make(1.0, [8.0, 4.0, 2.0], 3.0, dim=3)
    # main length scale is 8: (1 + 8) / 3 = 3
    assert np.isclose(model.len_up_rescaled, 3.0)


def test_len_up_rescaled_follows_len_scale_update():
    model = make(2.0, 3.0, 2.0)
    # (2 + 3) / 2 = 2.5
    assert np.isclose(model.len_up_rescaled, 2.5)
    model.len_scale = 10.0
    # (2 + 10) / 2 = 6
    assert np.isclose(model.len_up_rescaled, 6.0)


def test_len_up_rescaled_follows_len_low_update():
    model = make(2.0, 3.0, 2.0)
    model.len_low = 7.0
    # (7 + 3) / 2 = 5
    assert np.isclose(model.len_up_rescaled, 5.0)
