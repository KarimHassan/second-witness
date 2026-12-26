import gstools as gs
import pytest

from gstools.covmodel.sum_tools import sum_default_opt_arg_bounds


def _sum(*models):
    return gs.SumModel(*models, dim=2)


def _matched_bounds(summod, expected_by_value):
    # Each optional argument of the sum is identified by its distinct value,
    # so no assumption about key naming or ordering is needed.
    result = sum_default_opt_arg_bounds(summod)
    matched = []
    for key in summod.opt_arg:
        value = getattr(summod, key)
        for expected_value, model, name in expected_by_value:
            if value == pytest.approx(expected_value):
                expected = model.default_opt_arg_bounds()[name]
                matched.append((list(result[key]), list(expected)))
    return matched


def test_returns_dict():
    summod = _sum(gs.Matern(dim=2), gs.Stable(dim=2))
    assert isinstance(sum_default_opt_arg_bounds(summod), dict)


def test_keys_are_the_optional_arguments_of_the_sum_model():
    summod = _sum(gs.Matern(dim=2), gs.Stable(dim=2))
    result = sum_default_opt_arg_bounds(summod)
    assert set(result) == set(summod.opt_arg)
    # Matern has 1 optional argument (nu), Stable has 1 (alpha): 1 + 1 = 2
    assert len(result) == 2


def test_no_optional_arguments_gives_empty_dict():
    summod = _sum(gs.Gaussian(dim=2), gs.Exponential(dim=2))
    # 0 + 0 optional arguments = no entries
    assert sum_default_opt_arg_bounds(summod) == {}


def test_bounds_belong_to_the_matching_component():
    matern = gs.Matern(dim=2, nu=1.7)
    stable = gs.Stable(dim=2, alpha=0.9)
    summod = _sum(matern, stable)
    matched = _matched_bounds(
        summod, [(1.7, matern, "nu"), (0.9, stable, "alpha")]
    )
    # 1 (nu) + 1 (alpha) = 2 matched arguments
    assert len(matched) == 2
    for actual, expected in matched:
        assert actual == expected


def test_same_argument_name_in_different_model_types():
    stable = gs.Stable(dim=2, alpha=0.9)
    rational = gs.Rational(dim=2, alpha=3.3)
    summod = _sum(stable, rational)
    matched = _matched_bounds(
        summod, [(0.9, stable, "alpha"), (3.3, rational, "alpha")]
    )
    # two separate "alpha" arguments: 1 + 1 = 2
    assert len(sum_default_opt_arg_bounds(summod)) == 2
    assert len(matched) == 2
    for actual, expected in matched:
        assert actual == expected


def test_repeated_model_type_keeps_both_entries():
    first = gs.Matern(dim=2, nu=0.7)
    second = gs.Matern(dim=2, nu=2.5)
    summod = _sum(first, second)
    result = sum_default_opt_arg_bounds(summod)
    # one nu per Matern: 1 + 1 = 2
    assert len(result) == 2
    expected = list(first.default_opt_arg_bounds()["nu"])
    for bounds in result.values():
        assert list(bounds) == expected


def test_component_without_optional_arguments_adds_nothing():
    matern = gs.Matern(dim=2, nu=1.7)
    summod = _sum(gs.Gaussian(dim=2), matern)
    result = sum_default_opt_arg_bounds(summod)
    # 0 (Gaussian) + 1 (Matern nu) = 1
    assert len(result) == 1
    assert [list(b) for b in result.values()] == [
        list(matern.default_opt_arg_bounds()["nu"])
    ]


# NOT SETTLED: "default" bounds for a sum model could mean each component's class defaults or its current (possibly user-changed) opt_arg_bounds; which should be returned?
