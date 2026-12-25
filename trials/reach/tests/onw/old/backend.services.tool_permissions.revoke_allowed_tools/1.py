import uuid

from backend.services import tool_permissions
from backend.services.tool_permissions import revoke_allowed_tools


# Coverage is limited: the documentation gives no way to create or read permission
# rows. These tests do NOT verify that `always_allow` rows are dropped, or that
# `blocked` and `needs_approval` rows are kept.


def _unused_connector_id():
    # A fresh random id, so no rows can already exist for it.
    return f"test-connector-{uuid.uuid4().hex}"


def test_connector_without_rows_drops_nothing():
    # 0 rows exist for this id, so 0 `always_allow` rows can be dropped.
    assert revoke_allowed_tools(_unused_connector_id()) == 0


def test_return_value_is_an_integer_count():
    result = revoke_allowed_tools(_unused_connector_id())
    assert type(result) is int


def test_repeated_revocation_drops_nothing():
    connector_id = _unused_connector_id()
    # 0 rows before the first call, so 0 dropped.
    assert revoke_allowed_tools(connector_id) == 0
    # 0 rows - 0 dropped = 0 rows left, so 0 dropped again.
    assert revoke_allowed_tools(connector_id) == 0


def test_default_level_is_needs_approval():
    # The documentation says removing a row moves a tool to `needs_approval`.
    assert tool_permissions.DEFAULT_LEVEL == "needs_approval"


# NOT SETTLED: no API for seeding or reading permission rows is given, so which functions should tests use to create each level and confirm that only `always_allow` rows are removed for the chosen connector?
