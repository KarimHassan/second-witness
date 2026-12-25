import uuid

from backend.services.tool_permissions_v2 import reset_connector_permissions

# Coverage limit: the documentation does not say how rows are created or stored,
# so these tests do not check that existing rows are deleted, that a positive
# count is correct, or that other connectors are left untouched. Passing them is
# not evidence for those behaviours.


def _unused_connector_id():
    # A random ID, so no real connector's rows can be deleted by these tests.
    return f"test-connector-{uuid.uuid4().hex}"


def test_connector_without_rows_returns_zero():
    result = reset_connector_permissions(_unused_connector_id())
    # 0 rows exist for a fresh ID, so 0 rows are deleted
    assert result == 0


def test_return_value_is_an_int():
    result = reset_connector_permissions(_unused_connector_id())
    assert isinstance(result, int)


def test_repeated_reset_returns_zero():
    connector_id = _unused_connector_id()
    first = reset_connector_permissions(connector_id)
    second = reset_connector_permissions(connector_id)
    # 0 rows initially: 0 deleted
    assert first == 0
    # 0 rows remain: 0 - 0 = 0
    assert second == 0


# NOT SETTLED: whether "how many" counts deleted rows or distinct tools reset, which differ if one tool can have several rows; which should be returned?
