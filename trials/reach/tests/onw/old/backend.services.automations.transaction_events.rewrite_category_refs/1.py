# These tests check only the declared interface. They do NOT show that the function is correct.
# Its storage, category-action schema and instruction format are not given, so the rewriting,
# the regenerated instructions, the single row write and the returned count are all untested.
# Passing results should not be cited as evidence of that behaviour.

import inspect

import pytest

from backend.services.automations.transaction_events import rewrite_category_refs


def _signature():
    return inspect.signature(rewrite_category_refs, eval_str=True)


def test_takes_old_id_then_new_id():
    # documented parameters, in order: old_id, new_id
    assert list(_signature().parameters) == ["old_id", "new_id"]


@pytest.mark.parametrize(
    ("name", "annotation"),
    [
        ("old_id", str),  # documented as str
        ("new_id", str | None),  # documented as str | None
    ],
)
def test_parameter_is_required_with_documented_type(name, annotation):
    parameter = _signature().parameters[name]
    assert parameter.annotation == annotation
    assert parameter.default is inspect.Parameter.empty  # no default is documented


def test_declares_int_return():
    # documented return annotation: int
    assert _signature().return_annotation is int


def test_is_synchronous():
    # documented with "def", not "async def"
    assert not inspect.iscoroutinefunction(rewrite_category_refs)


# NOT SETTLED: the returned int has no stated meaning; does it count rows written, category actions rewritten, or something else?
# NOT SETTLED: new_id may be None; should the affected category action then be removed, disabled, or kept with no category?
