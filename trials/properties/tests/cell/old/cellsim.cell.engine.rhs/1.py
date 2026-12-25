# These tests do NOT show that rhs is numerically or biologically correct.
# The documentation gives no state layout, equations, parameter definitions or
# input constructors, so no expected dY/dt can be derived without guessing.
# A passing run confirms only the documented call interface.

import inspect

import pytest

from cellsim.cell.engine import rhs


def test_rhs_is_callable():
    # The documentation presents rhs as a function.
    assert callable(rhs)


def test_rhs_parameters_match_documented_signature():
    # Documented order: Y, aux, line, drug, p, k_cyc -> 6 parameters.
    names = list(inspect.signature(rhs).parameters)
    assert names == ["Y", "aux", "line", "drug", "p", "k_cyc"]


def test_rhs_has_no_undocumented_defaults():
    # The documented signature gives no defaults, including for drug
    # (Optional means None is allowed, not that the argument may be omitted).
    parameters = inspect.signature(rhs).parameters.values()
    assert all(x.default is inspect.Parameter.empty for x in parameters)


def test_rhs_numerical_behaviour_is_unverified():
    pytest.skip(
        "dY/dt, vectorisation, drug=None and the aux inputs are untested: "
        "the documentation does not define the state, equations or input types."
    )


# NOT SETTLED: the state and its equations are not given; what does each column of Y represent, which axis indexes cells, and what equation and time unit define each derivative (including the unit of k_cyc)?
# NOT SETTLED: the inputs are not defined; how are CellLine, Drug and Params constructed, and what are the exact aux keys, shapes, units and effects of arrest_h, forced_D, the multipliers and gs?
