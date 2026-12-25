# Scope: these tests do NOT show that category actions are rewritten or that
# instructions are regenerated. The documentation does not say where rows are
# stored or what they look like, so no matching row can be set up here.
# They check only the signature and the case where nothing refers to old_id.
# The calls use whatever storage the backend is configured with, so run them
# against a disposable database. They fail if the storage is not initialised.
import inspect
import typing
import uuid

import pytest

from backend.services.automations.transaction_events import rewrite_category_refs


def _unused_id():
    # A fresh random UUID, so no existing row should refer to it.
    return f"test-unused-{uuid.uuid4()}"


def test_parameters_match_documented_signature():
    parameters = inspect.signature(rewrite_category_refs).parameters
    assert list(parameters) == ["old_id", "new_id"]


def test_return_annotation_is_int():
    assert typing.get_type_hints(rewrite_category_refs)["return"] is int


@pytest.mark.parametrize("replace", [True, False], ids=["new_id_str", "new_id_none"])
def test_unreferenced_old_id_rewrites_nothing(replace):
    new_id = _unused_id() if replace else None
    result = rewrite_category_refs(_unused_id(), new_id)
    assert isinstance(result, int)
    # 0 references to old_id -> 0 rewrites
    assert result == 0


# NOT SETTLED: the meaning of the returned int. Does it count rewritten actions, rewritten automation rows, or something else when one row has several matching actions?
# NOT SETTLED: the effect of new_id=None. Should matching category actions be removed, set to uncategorised, or left in a disabled state, and what should the regenerated instructions say?
