# COVERAGE LIMIT: a pass here is NOT evidence that revoke_all revokes grants or
# deletes tokens. It only covers the empty case, against a stand-in connection.
# The outline gives no row columns, schema or database setup, so live grants and
# tokens cannot be created without guessing. Testing those needs a real test
# database and the fields accepted by insert_grant and insert_token.
#
# Assumptions: McpOAuthStore() takes no arguments (no constructor is shown), and
# the supplied connection is queried through execute() or exec_driver_sql().

import pytest

from backend.db.mcp_oauth_store import McpOAuthStore


class EmptyResult:
    """The result of any statement run against a database with no rows."""

    rowcount = 0

    def fetchall(self):
        return []

    def fetchmany(self, *args):
        return []

    def fetchone(self):
        return None

    def all(self):
        return []

    def first(self):
        return None

    def one_or_none(self):
        return None

    def scalar(self):
        return None

    def scalar_one_or_none(self):
        return None

    def scalars(self):
        return self

    def mappings(self):
        return self

    def __iter__(self):
        return iter([])


class EmptyConnection:
    def execute(self, *args, **kwargs):
        return EmptyResult()

    def exec_driver_sql(self, *args, **kwargs):
        return EmptyResult()


@pytest.mark.parametrize("reason", ["user_request", "security_reset"])
def test_revoke_all_with_nothing_existing_returns_zero(reason):
    result = McpOAuthStore().revoke_all(
        reason, "2026-01-01T00:00:00+00:00", conn=EmptyConnection()
    )

    assert isinstance(result, int)
    assert result == 0  # 0 live grants - 0 revoked = 0 remaining; nothing to count


def test_revoke_all_repeated_on_empty_store_returns_zero_each_time():
    store = McpOAuthStore()
    conn = EmptyConnection()

    first = store.revoke_all("user_request", "2026-01-01T00:00:00+00:00", conn=conn)
    second = store.revoke_all("user_request", "2026-01-01T00:00:01+00:00", conn=conn)

    assert first == 0  # no grants and no tokens: 0
    assert second == 0  # still no grants and no tokens: 0


# NOT SETTLED: the returned int has no stated meaning. Does it count grants revoked, tokens deleted, or both?
# NOT SETTLED: "live grant" is not defined. Is an expired but unrevoked grant live, and so revoked and counted?
