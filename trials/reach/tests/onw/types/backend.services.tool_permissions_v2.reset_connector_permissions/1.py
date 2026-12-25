import uuid

from backend.services.tool_permissions_v2 import reset_connector_permissions

# Coverage limit: the documentation gives no way to create or read permission rows,
# so deleting existing rows, returning a positive count, restoring the seed and
# leaving other connectors untouched are NOT verified by these tests.
# Random connector ids are used so that no existing connector's rows are deleted.


def _unused_connector_id():
    return f"test-connector-{uuid.uuid4().hex}"


def test_connector_without_rows_returns_zero():
    result = reset_connector_permissions(_unused_connector_id())
    assert result == 0  # 0 rows exist for a new id, so 0 rows are deleted


def test_return_value_is_an_integer_count():
    result = reset_connector_permissions(_unused_connector_id())
    assert type(result) is int  # the signature promises a count, not None or a bool


def test_repeated_reset_of_connector_without_rows_stays_zero():
    connector_id = _unused_connector_id()
    first = reset_connector_permissions(connector_id)
    second = reset_connector_permissions(connector_id)
    assert first == 0  # 0 rows before the first call
    assert second == 0  # 0 rows before - 0 deleted = 0 rows left to delete
