import pytest

from backend.db.mcp_oauth_store import McpOAuthStore

# Scope: the outline gives no row columns for clients, grants or tokens, so no
# rows are inserted. These tests cover only the empty-store behaviour. They do
# NOT show that live grants are revoked or that tokens are deleted.
# The outline shows no constructor arguments, so McpOAuthStore() is assumed.

NOW = "2026-01-15T12:00:00+00:00"
REASON = "test revoke all"


@pytest.fixture
def store():
    s = McpOAuthStore()
    # revoke_all is destructive, so never run it against a store that holds data.
    if s.list_clients() or s.list_live_grants():
        pytest.skip("store is not empty; use a disposable, empty database")
    return s


def test_returns_zero_when_nothing_exists(store):
    result = store.revoke_all(REASON, NOW)
    # 0 live grants and 0 tokens, so nothing can be counted: 0
    assert result == 0
    assert isinstance(result, int)


def test_repeated_calls_are_safe_when_nothing_exists(store):
    first = store.revoke_all(REASON, NOW)
    second = store.revoke_all(REASON, NOW)
    # first call: 0 existing - 0 revoked = 0 left; second call again revokes 0
    assert (first, second) == (0, 0)


def test_accepts_caller_supplied_connection(store):
    with store.transaction() as conn:
        result = store.revoke_all(REASON, NOW, conn=conn)
    # empty store: 0 live grants to revoke
    assert result == 0


def test_no_live_or_connected_grants_afterwards(store):
    store.revoke_all(REASON, NOW)
    # 0 grants before, none created by revoking: both lists are empty
    assert store.list_live_grants() == []
    assert store.list_connected_grants() == []


def test_does_not_create_clients(store):
    store.revoke_all(REASON, NOW)
    # 0 clients before + 0 created = 0
    assert store.list_clients() == []


# NOT SETTLED: the meaning of the returned int is not stated; is it the number of grants revoked, the number of tokens deleted, or the two combined?
