import re

import pytest

from gstools import Exponential, Gaussian, JBessel, Matern, Stable
from gstools.covmodel.base import SumModel


def _split(name):
    """Split an indexed optional-argument name '<arg>_<i>' into (arg, i)."""
    match = re.fullmatch(r"(.+)_(\d+)", name)
    assert match is not None, f"name without sub-model index: {name}"
    return match.group(1), int(match.group(2))


def _by_base(bounds):
    """Map base argument name to (index, bounds) for distinct base names."""
    result = {}
    for name, value in bounds.items():
        base, index = _split(name)
        assert base not in result
        result[base] = (index, list(value))
    return result


def test_returns_dict():
    model = SumModel(Matern(dim=3), Stable(dim=3))
    assert isinstance(model.default_opt_arg_bounds(), dict)


def test_empty_sum_has_no_optional_bounds():
    # pure nugget model: no sub-models, so 0 optional arguments
    assert SumModel().default_opt_arg_bounds() == {}


def test_sub_models_without_optional_arguments():
    # Gaussian has 0 optional args, Exponential has 0: 0 + 0 = 0 entries
    model = SumModel(Gaussian(dim=3), Exponential(dim=3))
    assert model.default_opt_arg_bounds() == {}


def test_single_model_bounds_match_sub_model():
    sub = Matern(dim=3)
    result = SumModel(sub).default_opt_arg_bounds()
    # Matern has one optional argument (nu), so one indexed entry
    assert len(result) == 1
    index, bounds = _by_base(result)["nu"]
    assert bounds == list(sub.default_opt_arg_bounds()["nu"])


def test_different_models_bounds_and_indices():
    first = Matern(dim=3)
    second = Stable(dim=3)
    result = _by_base(SumModel(first, second).default_opt_arg_bounds())
    # nu from Matern + alpha from Stable
    assert set(result) == {"nu", "alpha"}
    assert result["nu"][1] == list(first.default_opt_arg_bounds()["nu"])
    assert result["alpha"][1] == list(second.default_opt_arg_bounds()["alpha"])
    # second sub-model index = first sub-model index + 1
    assert result["alpha"][0] == result["nu"][0] + 1


def test_index_counts_models_without_optional_arguments():
    result = SumModel(
        Matern(dim=3), Gaussian(dim=3), Stable(dim=3)
    ).default_opt_arg_bounds()
    result = _by_base(result)
    # Stable is two positions after Matern: 2 - 0 = 2
    assert result["alpha"][0] - result["nu"][0] == 2


def test_repeated_model_type_gets_separate_entries():
    sub = Stable(dim=3)
    result = SumModel(Stable(dim=3), Stable(dim=3)).default_opt_arg_bounds()
    split = sorted(_split(name) for name in result)
    # 2 models * 1 optional argument = 2 entries
    assert [base for base, _ in split] == ["alpha", "alpha"]
    # consecutive sub-model indices: difference 1
    assert split[1][1] - split[0][1] == 1
    for value in result.values():
        assert list(value) == list(sub.default_opt_arg_bounds()["alpha"])


def test_keys_match_opt_arg_names():
    model = SumModel(Matern(dim=3), Gaussian(dim=3), Stable(dim=3))
    result = model.default_opt_arg_bounds()
    assert set(result) == set(model.opt_arg)
    # 1 (Matern) + 0 (Gaussian) + 1 (Stable) = 2
    assert len(result) == 2


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_dimension_dependent_bounds(dim):
    sub = JBessel(dim=dim)
    model = SumModel(JBessel(dim=dim), dim=dim)
    result = _by_base(model.default_opt_arg_bounds())
    assert result["nu"][1] == list(sub.default_opt_arg_bounds()["nu"])


def test_bounds_are_used_in_arg_bounds():
    model = SumModel(Matern(dim=3), Stable(dim=3))
    for name, bounds in model.default_opt_arg_bounds().items():
        assert list(model.arg_bounds[name]) == list(bounds)


def test_default_values_lie_within_bounds():
    model = SumModel(Matern(dim=3), Stable(dim=3))
    for name, bounds in model.default_opt_arg_bounds().items():
        value = getattr(model, name)
        assert bounds[0] <= value <= bounds[1]


# LOOKS WRONG: "`var_<i>` and `length_scale_<i>`" and "set by `vars` and `length_scales`", I would expect `len_scale_<i>` and `len_scales`, because the documented parameter is `len_scales` and no `length_scales` parameter is listed.
# LOOKS WRONG: "length scale of the sum model is the variance-weighted sum", I would expect the variance-weighted mean (weights var_i / total var), because an unnormalized sum of var_i * len_i does not have units of length.
# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", because `nugget_bounds` already covers the nugget.

# NOT SETTLED: Whether the index `<i>` in optional-argument names starts at 0 or 1; which is it?
# NOT SETTLED: Whether `default_opt_arg_bounds` should reflect bounds changed by the user on a sub-model with `set_arg_bounds`, or only the class defaults; which is meant?
