# Coverage is limited: the documentation names no way to store or read a decision,
# so no rows can be seeded without guessing at the module's API. These tests do NOT
# show that stored rows are dropped, that the count is right when rows exist, that
# other connectors are left alone, or that tools return to unset rather than to a
# stored `needs_approval`. A function that always returned 0 would pass them.
import uuid

import pytest

from backend.services.tool_permissions import clear_connector_permissions


def _fresh_id():
    # A random id that no earlier decision can have been stored under.
    return f"test-connector-{uuid.uuid4().hex}"


def test_unknown_connector_drops_no_rows():
    # 0 stored rows for a new id -> 0 rows dropped
    assert clear_connector_permissions(_fresh_id()) == 0


def test_return_value_is_an_integer_count():
    result = clear_connector_permissions(_fresh_id())
    # documented return type is int; a row count is not a bool or None
    assert type(result) is int


def test_repeated_clear_of_unknown_connector_stays_zero():
    connector_id = _fresh_id()
    first = clear_connector_permissions(connector_id)
    second = clear_connector_permissions(connector_id)
    # first: 0 stored - 0 dropped = 0 left, so second also drops 0
    assert (first, second) == (0, 0)


@pytest.mark.parametrize("suffix", ["plain", "with space", "with-dash_and.dot", "ünïcode"])
def test_unknown_ids_of_various_spellings_drop_no_rows(suffix):
    # 0 stored rows under each new id -> 0 dropped
    assert clear_connector_permissions(f"{_fresh_id()}-{suffix}") == 0
