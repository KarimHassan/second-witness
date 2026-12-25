import uuid

from backend.services.tool_permissions import revoke_allowed_tools

# COVERAGE LIMIT: a pass here is NOT evidence that revocation works.
# The documentation does not say how permission rows are created or read, so
# these tests cannot seed `always_allow`, `blocked` or `needs_approval` rows.
# Untested: that grants are dropped, that the count matches them, that other
# rows survive, and that other connectors are unaffected.
# A function that always returned 0 would pass every test in this file.
# Random connector ids are used so that no existing permissions are targeted.


def _unused_connector_id():
    return f"test-connector-{uuid.uuid4().hex}"


def test_connector_without_rows_drops_nothing():
    result = revoke_allowed_tools(_unused_connector_id())

    # 0 always_allow rows for a new id -> 0 rows dropped
    assert result == 0


def test_return_value_is_an_int():
    result = revoke_allowed_tools(_unused_connector_id())

    # documented return type is a row count: int
    assert isinstance(result, int)


def test_repeated_call_still_drops_nothing():
    connector_id = _unused_connector_id()

    first = revoke_allowed_tools(connector_id)
    second = revoke_allowed_tools(connector_id)

    # 0 rows before the first call, and revoking adds no grants: 0, then 0
    assert (first, second) == (0, 0)
