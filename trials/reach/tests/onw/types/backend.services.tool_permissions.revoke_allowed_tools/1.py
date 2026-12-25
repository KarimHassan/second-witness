# NOTE: These tests do NOT verify that `always_allow` rows are removed, that
# `blocked` and `needs_approval` rows survive, or that other connectors are left
# alone. The material provided gives no way to create or read permission rows.
# Passing these tests is not evidence that the function's main behaviour is correct.
# Each call uses a fresh random id, so no existing connector's grants are targeted.
import uuid

from backend.services.tool_permissions import revoke_allowed_tools


def _unused_connector_id():
    return f"test-connector-{uuid.uuid4().hex}"


def test_connector_with_no_rows_drops_nothing():
    result = revoke_allowed_tools(_unused_connector_id())
    # no rows for a new id, so 0 always_allow rows dropped = 0
    assert result == 0


def test_return_value_is_an_integer_count():
    result = revoke_allowed_tools(_unused_connector_id())
    # signature says int; a count, not None or a bool
    assert type(result) is int


def test_repeated_revoke_with_no_rows_stays_zero():
    connector_id = _unused_connector_id()
    first = revoke_allowed_tools(connector_id)
    second = revoke_allowed_tools(connector_id)
    # 0 rows before the first call, 0 dropped; still 0 before the second
    assert (first, second) == (0, 0)


def test_default_level_is_needs_approval():
    from backend.services.tool_permissions import DEFAULT_LEVEL

    # dropping a row returns a tool to DEFAULT_LEVEL, and the documentation says
    # dropping a `blocked` row would move it to `needs_approval`
    assert DEFAULT_LEVEL == "needs_approval"
