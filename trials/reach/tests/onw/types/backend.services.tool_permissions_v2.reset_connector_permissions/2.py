# Coverage limit: the documentation gives no way to create or read permission rows.
# These tests therefore cover only connectors with no rows. They do NOT verify that
# existing rows are deleted, that they are counted correctly, that tools return to
# their seed, or that other connectors are left untouched. Passing them is not
# evidence that the function is correct in those respects.
# Each test uses a random connector id, so no existing connector's rows are targeted.
import uuid

from backend.services.tool_permissions_v2 import reset_connector_permissions


def _unused_connector_id():
    return f"test-connector-{uuid.uuid4().hex}"


def test_connector_without_rows_returns_zero():
    result = reset_connector_permissions(_unused_connector_id())
    assert result == 0  # 0 rows exist for a new id, so 0 rows are deleted


def test_return_value_is_an_int():
    result = reset_connector_permissions(_unused_connector_id())
    assert type(result) is int  # the signature says int (a row count)


def test_repeated_reset_returns_zero():
    connector_id = _unused_connector_id()
    first = reset_connector_permissions(connector_id)
    second = reset_connector_permissions(connector_id)
    assert first == 0  # 0 rows existed
    assert second == 0  # 0 existing - 0 deleted = 0 rows left to delete
