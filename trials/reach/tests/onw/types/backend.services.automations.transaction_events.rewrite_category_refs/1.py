# These tests check only the declared interface. They do NOT show that rows are
# rewritten, instructions regenerated, or the returned count is right. The
# documentation does not say where the rows are stored or how to set them up,
# so no behavioral test can be written from it without guessing.
import inspect
import typing

import pytest

from backend.services.automations.transaction_events import rewrite_category_refs


def test_takes_old_id_then_new_id():
    parameters = inspect.signature(rewrite_category_refs).parameters
    # documented signature: (old_id, new_id) -> 2 parameters, in that order
    assert list(parameters) == ["old_id", "new_id"]


@pytest.mark.parametrize("name", ["old_id", "new_id"])
def test_parameter_has_no_default(name):
    parameter = inspect.signature(rewrite_category_refs).parameters[name]
    # the documented signature declares no default for either argument
    assert parameter.default is inspect.Parameter.empty


@pytest.mark.parametrize(
    "name, expected",
    [
        ("old_id", str),  # documented as str
        ("new_id", typing.Optional[str]),  # documented as str | None
        ("return", int),  # documented as -> int
    ],
)
def test_declared_type(name, expected):
    assert typing.get_type_hints(rewrite_category_refs)[name] == expected


def test_is_synchronous():
    # documented with "def", not "async def"
    assert not inspect.iscoroutinefunction(rewrite_category_refs)


# NOT SETTLED: the returned int has no stated meaning; does it count rows written, actions rewritten or something else, including when nothing matches?
# NOT SETTLED: the effect of new_id=None is not stated; should a matching action be removed, have its category cleared, or be handled another way?
