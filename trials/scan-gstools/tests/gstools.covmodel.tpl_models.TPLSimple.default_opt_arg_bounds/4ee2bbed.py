import pytest

from gstools.covmodel.tpl_models import TPLSimple

DIMS = [1, 2, 3, 5]


@pytest.mark.parametrize("dim", DIMS)
def test_bounds_is_dict_with_only_nu(dim):
    bounds = TPLSimple(dim=dim).default_opt_arg_bounds()
    assert isinstance(bounds, dict)
    # the documented dictionary has the single key "nu"
    assert set(bounds) == {"nu"}


@pytest.mark.parametrize(
    "dim, lower",
    [
        (1, 1.0),  # (1 + 1) / 2 = 1.0
        (2, 1.5),  # (2 + 1) / 2 = 1.5
        (3, 2.0),  # (3 + 1) / 2 = 2.0
        (5, 3.0),  # (5 + 1) / 2 = 3.0
    ],
)
def test_nu_lower_bound_matches_validity_condition(dim, lower):
    # The class notes and standard range give nu >= (dim + 1) / 2.
    # The method docstring's dim / 2 - 1 contradicts this and would admit
    # invalid correlation functions (e.g. a negative nu for dim = 1).
    bounds = TPLSimple(dim=dim).default_opt_arg_bounds()
    assert bounds["nu"][0] == pytest.approx(lower)


@pytest.mark.parametrize("dim", DIMS)
def test_nu_upper_bound_is_50(dim):
    bounds = TPLSimple(dim=dim).default_opt_arg_bounds()
    # both docstrings state an upper bound of 50.0
    assert bounds["nu"][1] == pytest.approx(50.0)


# LOOKS WRONG: the method gives the lower bound of nu as dim/2 - 1, I would expect (dim+1)/2, because the class notes and standard range say so and a truncated power law is not positive definite below it.
# LOOKS WRONG: "Other Parameters" gives the default of nu as dim/2, I would expect (dim+1)/2, because the notes say so and dim/2 lies below the stated standard range.
