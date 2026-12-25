# These tests check only the interface of rhs. They do NOT show that its numerical output is correct.
# The documentation gives no equations, state layout, input construction or aux key names for the
# heterogeneity multipliers, so no expected dY/dt value can be derived without guessing.
import inspect

from cellsim.cell.engine import rhs


def test_rhs_is_callable():
    # Documented as a function.
    assert callable(rhs)


def test_rhs_parameter_names_and_order():
    # Documented signature: (Y, aux, line, drug, p, k_cyc), 6 parameters.
    names = list(inspect.signature(rhs).parameters)
    assert names == ["Y", "aux", "line", "drug", "p", "k_cyc"]


def test_rhs_parameters_have_no_defaults():
    # None of the 6 documented parameters has a default, including the Optional `drug`.
    parameters = inspect.signature(rhs).parameters.values()
    assert all(param.default is inspect.Parameter.empty for param in parameters)


# NOT SETTLED: the layout of Y and the equation for each derivative are not given; which state variables (in what order, shape and units) does Y hold, and what is dY/dt for each, including the effect of arrest_h, forced_D, gs and drug=None?
# NOT SETTLED: the inputs cannot be built from this documentation; what are the fields and units of CellLine, Drug, Params and k_cyc, the aux key names for the multipliers, and the time unit of dY/dt?
