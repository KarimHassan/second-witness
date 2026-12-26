import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLExponential


def _bounds(**kwargs):
    return TPLExponential(**kwargs).default_opt_arg_bounds()


def test_returns_dict():
    assert isinstance(_bounds(), dict)


def test_keys_are_exactly_the_optional_arguments():
    # documented: {"hurst": ..., "len_low": ...}
    assert set(_bounds()) == {"hurst", "len_low"}


def test_hurst_bounds():
    # documented: [0, 1, "oo"], i.e. the open interval (0, 1)
    assert list(_bounds()["hurst"]) == [0, 1, "oo"]


def test_len_low_bounds():
    # documented: [0, inf, "cc"], i.e. the closed interval [0, inf]
    lower, upper, kind = _bounds()["len_low"]
    assert lower == 0
    assert np.isposinf(upper)
    assert kind == "cc"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dim": 1},
        {"dim": 2, "var": 2.5, "len_scale": 10.0},
        {"hurst": 0.25, "len_low": 3.0},
        {"var": 0.1, "nugget": 1.0, "hurst": 0.4},
    ],
)
def test_bounds_do_not_depend_on_model_parameters(kwargs):
    bounds = _bounds(**kwargs)
    assert set(bounds) == {"hurst", "len_low"}
    # documented: hurst in (0, 1), len_low in [0, inf]
    assert list(bounds["hurst"]) == [0, 1, "oo"]
    assert list(bounds["len_low"]) == [0, np.inf, "cc"]


def test_documented_defaults_lie_within_bounds():
    bounds = _bounds()
    # documented default hurst = 0.5: 0 < 0.5 < 1
    assert bounds["hurst"][0] < 0.5 < bounds["hurst"][1]
    # documented default len_low = 0.0: 0 <= 0.0 <= inf (lower end closed)
    assert bounds["len_low"][0] <= 0.0 <= bounds["len_low"][1]
    assert bounds["len_low"][2][0] == "c"


def test_modifying_result_does_not_affect_later_calls():
    model = TPLExponential()
    first = model.default_opt_arg_bounds()
    first.pop("hurst")
    second = model.default_opt_arg_bounds()
    # documented: hurst in (0, 1)
    assert list(second["hurst"]) == [0, 1, "oo"]


# LOOKS WRONG: hurst bounds are given as (0, 1) with default 0.5, but the parameter list says 0<H<1/2; I would expect upper bound 1/2 for Exponential modes (as in Di Federico and Neuman 1997) or a corrected statement, since the two contradict each other and the default sits on the excluded endpoint.
