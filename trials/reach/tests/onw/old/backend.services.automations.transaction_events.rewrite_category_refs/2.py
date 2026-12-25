# SCOPE: these tests check only the declared interface. They do NOT show that the rewrite is correct.
# The documentation does not say where the rows are stored or what they look like, so a behavioural
# test would have to guess, and calling the function blind could modify real data.
import inspect
import typing

import pytest

from backend.services.automations.transaction_events import rewrite_category_refs


def test_is_synchronous_function():
    # documented as `def`, not `async def`
    assert callable(rewrite_category_refs)
    assert not inspect.iscoroutinefunction(rewrite_category_refs)


def test_parameter_names_and_order():
    # signature lists old_id first, then new_id: 2 parameters
    parameters = inspect.signature(rewrite_category_refs).parameters
    assert list(parameters) == ["old_id", "new_id"]


@pytest.mark.parametrize("name", ["old_id", "new_id"])
def test_parameter_has_no_default(name):
    # neither documented parameter has a default value
    parameter = inspect.signature(rewrite_category_refs).parameters[name]
    assert parameter.default is inspect.Parameter.empty


def test_declared_types():
    # old_id: str; new_id: str or None; return: int
    hints = typing.get_type_hints(rewrite_category_refs)
    assert hints["old_id"] is str
    assert set(typing.get_args(hints["new_id"])) == {str, type(None)}
    assert hints["return"] is int


# NOT SETTLED: the meaning of the returned int. Does it count rows written, actions rewritten, or something else, and are unchanged matches included?
# NOT SETTLED: the effect of new_id=None. Should a matching action be removed, disabled, or kept with no category, and what should its regenerated instruction say?
