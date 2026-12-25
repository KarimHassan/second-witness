# SCOPE: these tests cover only the empty-store case. They are NOT evidence that live
# grants get revoked or tokens get deleted. Seeding either needs the required row
# fields for insert_grant and insert_token, which the outline does not give.
#
# SAFETY: revoke_all is destructive and the outline shows no way to select an isolated
# database. The fixture skips if it sees a live grant. It cannot detect tokens that
# have no live grant, so run this only against a disposable test database.

import pytest

from backend.db.mcp_oauth_store import McpOAuthStore

REASON = "test-revoke-all"
NOW = "2026-01-01T00:00:00+00:00"


@pytest.fixture
def store():
    s = McpOAuthStore()
    if s.list_live_grants():
        pytest.skip("store holds live grants; refusing to revoke existing data")
    return s


def test_revoke_all_with_nothing_returns_zero(store):
    result = store.revoke_all(REASON, NOW)
    # 0 live grants and no seeded tokens: nothing to revoke or delete, so 0
    assert result == 0


def test_revoke_all_returns_an_int(store):
    result = store.revoke_all(REASON, NOW)
    # documented return type is int
    assert isinstance(result, int)


def test_revoke_all_repeated_calls_are_safe(store):
    first = store.revoke_all(REASON, NOW)
    second = store.revoke_all(REASON, NOW)
    # 0 existing before the first call, 0 - 0 = 0 remaining before the second
    assert (first, second) == (0, 0)


def test_revoke_all_accepts_caller_connection(store):
    with store.transaction() as conn:
        result = store.revoke_all(REASON, NOW, conn=conn)
    # 0 live grants and no seeded tokens, so 0 on a supplied connection too
    assert result == 0


def test_revoke_all_leaves_no_live_or_connected_grants(store):
    store.revoke_all(REASON, NOW)
    # every live grant is revoked, so 0 live grants remain
    assert store.list_live_grants() == []
    # connected grants are a subset of live grants, so 0 remain
    assert store.list_connected_grants() == []


# NOT SETTLED: the returned int could count revoked grants or deleted tokens (or both); which does revoke_all return?
