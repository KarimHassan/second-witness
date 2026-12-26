import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLGaussian


def _bounds(**kwargs):
    return TPLGaussian(**kwargs).default_opt_arg_bounds()


def test_returns_dict():
    assert isinstance(_bounds(), dict)


def test_has_exactly_documented_keys():
    # documented: {"hurst": [...], "len_low": [...]}
    assert set(_bounds()) == {"hurst", "len_low"}


def test_hurst_bounds():
    # documented: [0, 1, "oo"], i.e. 0 < H < 1 with both ends open
    assert list(_bounds()["hurst"]) == [0, 1, "oo"]


def test_len_low_bounds():
    # documented: [0, inf, "cc"]
    lower, upper, kind = _bounds()["len_low"]
    assert lower == 0
    assert np.isposinf(upper)
    assert kind == "cc"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dim": 1},
        {"dim": 2, "var": 2.5, "len_scale": 10.0},
        {"dim": 3, "hurst": 0.8, "len_low": 4.0},
    ],
)
def test_bounds_do_not_depend_on_model_parameters(kwargs):
    # the documented dictionary is a constant
    bounds = _bounds(**kwargs)
    assert set(bounds) == {"hurst", "len_low"}
    assert list(bounds["hurst"]) == [0, 1, "oo"]
    assert list(bounds["len_low"]) == [0, np.inf, "cc"]


def test_default_optional_arguments_lie_within_bounds():
    model = TPLGaussian()
    bounds = model.default_opt_arg_bounds()
    # documented default hurst = 0.5, and 0 < 0.5 < 1
    assert model.hurst == pytest.approx(0.5)
    assert bounds["hurst"][0] < model.hurst < bounds["hurst"][1]
    # documented default len_low = 0.0, and 0 <= 0.0 <= inf
    assert model.len_low == pytest.approx(0.0)
    assert bounds["len_low"][0] <= model.len_low <= bounds["len_low"][1]


@pytest.mark.parametrize("hurst", [0.01, 0.5, 0.99])
def test_hurst_inside_bounds_is_accepted(hurst):
    # each value satisfies 0 < H < 1
    model = TPLGaussian(hurst=hurst)
    assert model.hurst == pytest.approx(hurst)


@pytest.mark.parametrize("len_low", [0.0, 1.0, 1000.0])
def test_len_low_inside_bounds_is_accepted(len_low):
    # each value satisfies len_low >= 0
    model = TPLGaussian(len_low=len_low, len_scale=2.0)
    assert model.len_low == pytest.approx(len_low)
    # len_up = len_low + len_scale = len_low + 2
    assert model.len_up == pytest.approx(len_low + 2.0)


# LOOKS WRONG: len_low bounds are stated as [0, inf, "cc"], I would expect [0, inf, "co"], because an infinite len_low gives len_up = inf and leaves the truncated power law (len_up^2H - len_low^2H) undefined.
