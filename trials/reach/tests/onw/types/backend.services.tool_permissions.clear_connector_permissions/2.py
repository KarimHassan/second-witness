"""Tests for clear_connector_permissions, based only on its documentation.

COVERAGE LIMIT: the documentation names no way to store or read a decision, so
these tests cannot create rows. They do NOT verify that stored rows are removed,
that the count is right when rows exist, that other connectors are left alone,
or that tools return to unset instead of `needs_approval`. Passing them is not
evidence of those behaviours.

Each test uses a freshly generated id, so no existing connector is targeted.
"""

import uuid

import pytest

from backend.services.tool_permissions import clear_connector_permissions


def _unused_id():
    return f"test-connector-{uuid.uuid4().hex}"


def test_unknown_connector_drops_no_rows():
    result = clear_connector_permissions(_unused_id())
    # no decision was ever stored for this id, so rows dropped = 0
    assert result == 0


def test_return_value_is_an_integer_count():
    result = clear_connector_permissions(_unused_id())
    # the signature says int; bool is excluded because the value is a count
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_repeated_clear_drops_no_rows():
    connector_id = _unused_id()
    first = clear_connector_permissions(connector_id)
    second = clear_connector_permissions(connector_id)
    # nothing stored: 0 rows on the first call
    assert first == 0
    # nothing stored between the calls: 0 rows on the second
    assert second == 0


@pytest.mark.parametrize("suffix", ["-a", "_b", ".c", " d", "-é"])
def test_unknown_ids_with_ordinary_punctuation_drop_no_rows(suffix):
    result = clear_connector_permissions(_unused_id() + suffix)
    # no decision was ever stored for this id, so rows dropped = 0
    assert result == 0
