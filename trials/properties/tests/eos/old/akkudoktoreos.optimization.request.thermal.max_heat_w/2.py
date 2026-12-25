# WARNING: these tests do NOT show that max_heat_w returns the correct value.
# The fields of HeatPumpProfile and the layout of its performance map were not
# provided, so no profile could be built and no expected value could be computed
# without guessing. Only the import and the stated signature are checked.
# A passing run must not be cited as evidence that the calculation is correct.

import inspect
import typing

import pytest

from akkudoktoreos.optimization.request.thermal import max_heat_w


def test_max_heat_w_is_callable():
    assert callable(max_heat_w)


def test_max_heat_w_takes_one_parameter_named_profile():
    # From the stated signature: max_heat_w(profile)
    assert list(inspect.signature(max_heat_w).parameters) == ["profile"]


def test_max_heat_w_is_annotated_to_return_float():
    # From the stated signature: -> float
    assert typing.get_type_hints(max_heat_w)["return"] is float


def test_max_heat_w_returns_largest_heat_of_performance_map():
    pytest.skip(
        "NOT VERIFIED: the HeatPumpProfile schema was not provided, "
        "so the returned value is untested."
    )


# LOOKS WRONG: "The delivered heat of a defrost cannot take more heat from the room than this", but I would expect a limit on the heat a defrost removes from the room, because a defrost that takes heat from the room is not delivering it.
# NOT SETTLED: The documentation does not define the profile's fields or performance map layout; which field and unit hold the heat output whose maximum is returned?
