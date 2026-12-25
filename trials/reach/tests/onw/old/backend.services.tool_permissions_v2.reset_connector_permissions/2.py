# Limit of this evidence: the documentation names no way to create or read permission rows,
# so these tests do not seed any. They do NOT verify that rows are deleted, that a positive
# count is correct, that tools return to their seed, or that other connectors are untouched.
# They check only the case of a connector with no rows. Random ids are used so that
# running them does not target any real connector's permissions.
import uuid

import pytest

from backend.services.tool_permissions_v2 import reset_connector_permissions


def _unused_connector_id() -> str:
    return f"test-nonexistent-{uuid.uuid4().hex}"


def test_connector_without_rows_returns_zero():
    result = reset_connector_permissions(_unused_connector_id())
    assert result == 0  # 0 rows exist for a new random id, so 0 are deleted


def test_return_value_is_an_integer_count():
    result = reset_connector_permissions(_unused_connector_id())
    assert type(result) is int  # documented as -> int


def test_repeated_reset_returns_zero():
    connector_id = _unused_connector_id()
    first = reset_connector_permissions(connector_id)
    second = reset_connector_permissions(connector_id)
    assert first == 0  # 0 rows existed
    assert second == 0  # 0 rows existed - 0 deleted by the first call = 0 left to delete


@pytest.mark.parametrize("call_number", [1, 2, 3])
def test_each_unused_connector_returns_zero(call_number):
    result = reset_connector_permissions(_unused_connector_id())
    assert result == 0  # 0 rows for this id, so 0 deleted
