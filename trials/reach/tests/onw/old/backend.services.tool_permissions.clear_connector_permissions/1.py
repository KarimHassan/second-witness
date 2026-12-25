# Coverage limit: only the case with no stored decisions is tested here.
# The documentation names no way to store or read a decision, so these tests
# do NOT check that rows are dropped, that the count of dropped rows is right,
# that tools return to unset, or that other connectors are left alone.
# Passing them is not evidence for those behaviours.
# Random ids are used so that no real connector's decisions are cleared.
import uuid

from backend.services.tool_permissions import clear_connector_permissions


def _unused_connector_id() -> str:
    return f"test-connector-{uuid.uuid4().hex}"


def test_connector_with_no_stored_decisions_drops_zero_rows():
    # no decisions stored for a fresh id, so rows dropped = 0
    assert clear_connector_permissions(_unused_connector_id()) == 0


def test_return_value_is_an_integer_count():
    result = clear_connector_permissions(_unused_connector_id())
    assert isinstance(result, int)
    assert not isinstance(result, bool)


def test_repeated_clear_drops_zero_rows():
    connector_id = _unused_connector_id()
    # nothing stored: 0 rows exist, 0 dropped
    assert clear_connector_permissions(connector_id) == 0
    # still nothing stored: 0 - 0 = 0 rows left to drop
    assert clear_connector_permissions(connector_id) == 0
