import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLStable

# Documented return value of default_opt_arg_bounds:
# {"hurst": [0, 1, "oo"], "alpha": [0, 2, "oc"], "len_low": [0, inf, "cc"]}
EXPECTED = {
    "hurst": [0.0, 1.0, "oo"],  # documented: (0, 1), both ends open
    "alpha": [0.0, 2.0, "oc"],  # documented: (0, 2], upper end closed
    "len_low": [0.0, np.inf, "cc"],  # documented: [0, inf], both ends closed
}


def test_returns_dict():
    assert isinstance(TPLStable().default_opt_arg_bounds(), dict)


def test_keys_are_exactly_the_optional_arguments():
    bounds = TPLStable().default_opt_arg_bounds()
    # three documented optional arguments: hurst, alpha, len_low
    assert set(bounds) == {"hurst", "alpha", "len_low"}


@pytest.mark.parametrize("name", ["hurst", "alpha", "len_low"])
def test_bound_matches_documentation(name):
    bounds = TPLStable().default_opt_arg_bounds()
    # expected [lower, upper, interval type] as listed in EXPECTED
    assert list(bounds[name]) == EXPECTED[name]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dim": 1},
        {"dim": 2, "var": 3.0, "len_scale": 10.0},
        {"dim": 3, "hurst": 0.2, "alpha": 0.8, "len_low": 5.0},
        {"hurst": 0.9, "alpha": 2.0, "nugget": 0.5},
    ],
)
def test_bounds_do_not_depend_on_model_parameters(kwargs):
    bounds = TPLStable(**kwargs).default_opt_arg_bounds()
    # the documented bounds are constants, so every instance gives the same ones
    assert {key: list(value) for key, value in bounds.items()} == EXPECTED


@pytest.mark.parametrize(
    "name, default",
    [
        ("hurst", 0.5),  # documented default; 0 < 0.5 < 1
        ("alpha", 1.5),  # documented default; 0 < 1.5 <= 2
        ("len_low", 0.0),  # documented default; 0 <= 0.0 <= inf
    ],
)
def test_documented_default_lies_within_bounds(name, default):
    low, high, kind = TPLStable().default_opt_arg_bounds()[name]
    above = low <= default if kind[0] == "c" else low < default
    below = default <= high if kind[1] == "c" else default < high
    assert above and below


def test_closed_ends_are_accepted_by_the_model():
    # alpha = 2 is the closed upper end of (0, 2]
    # len_low = 0 is the closed lower end of [0, inf]
    model = TPLStable(hurst=0.5, alpha=2.0, len_low=0.0)
    assert model.alpha == pytest.approx(2.0)
    assert model.len_low == pytest.approx(0.0)


# LOOKS WRONG: hurst is given the range (0, 1) in "Other Parameters" and in the bounds, but the Notes state 0 < H < alpha/2; I would expect an upper limit that depends on alpha, since the two disagree for every alpha < 2.
# LOOKS WRONG: len_low has bounds [0, inf, "cc"], which admits len_low = inf; I would expect [0, inf) because len_up = len_low + len_scale and the variance formula becomes inf - inf there.
