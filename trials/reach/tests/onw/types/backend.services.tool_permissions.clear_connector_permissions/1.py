# Coverage limit: these tests do NOT show that stored decisions are removed.
# The documentation given names no way to store or read a decision, so the
# positive-count case, the return of tools to unset (not `needs_approval`) and
# the isolation of other connectors are untested. A function that always
# returned 0 would pass this file.

import uuid

from backend.services.tool_permissions import clear_connector_permissions


def _unused_id():
    # A random id has no stored decisions and cannot collide with a real connector.
    return f"test-connector-{uuid.uuid4().hex}"


def test_connector_without_decisions_drops_no_rows():
    result = clear_connector_permissions(_unused_id())
    # 0 stored rows for a new id -> 0 rows dropped
    assert result == 0


def test_return_value_is_an_integer_count():
    result = clear_connector_permissions(_unused_id())
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_repeated_clear_drops_no_rows():
    connector_id = _unused_id()
    clear_connector_permissions(connector_id)
    # every row was forgotten by the first call -> 0 rows remain to drop
    assert clear_connector_permissions(connector_id) == 0
