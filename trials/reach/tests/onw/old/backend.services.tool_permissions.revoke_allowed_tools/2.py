import uuid

from backend.services.tool_permissions import revoke_allowed_tools

# COVERAGE LIMIT: these tests are NOT evidence that the function is correct.
# The documentation gives no way to create or read permission rows, so none of
# the following is tested: that `always_allow` rows are dropped, that the count
# matches them, that `blocked` and `needs_approval` rows survive, or that other
# connectors are untouched. A function that always returns 0 would pass.
# Testing these needs the documented API for setting and reading permissions.


def _unused_connector_id():
    # A random id, so no real connector's permissions can be revoked.
    return f"test-connector-{uuid.uuid4().hex}"


def test_connector_without_rows_drops_nothing():
    result = revoke_allowed_tools(_unused_connector_id())

    # 0 always_allow rows exist for a new id, so 0 rows are dropped
    assert result == 0


def test_return_value_is_an_integer_count():
    result = revoke_allowed_tools(_unused_connector_id())

    # documented return type is int: a count of dropped rows
    assert isinstance(result, int)


def test_repeated_call_on_connector_without_rows_drops_nothing():
    connector_id = _unused_connector_id()

    first = revoke_allowed_tools(connector_id)
    second = revoke_allowed_tools(connector_id)

    # 0 rows before the first call, so 0 dropped
    assert first == 0
    # 0 - 0 = 0 rows remain, so 0 dropped again
    assert second == 0
