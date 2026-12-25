import contextlib
import datetime
import gc
import itertools
import re

import pytest
import sqlalchemy as sa
from sqlalchemy.pool import StaticPool

from backend.db.mcp_oauth_store import McpOAuthStore

NOW = "2030-01-02T00:00:00+00:00"
EARLIER = "2030-01-01T00:00:00+00:00"
FUTURE = "2999-01-01T00:00:00+00:00"
_seq = itertools.count(1)


def _find_table(word):
    # The schema is discovered from the SQLAlchemy tables loaded by the import.
    found = [
        t for t in gc.get_objects()
        if isinstance(t, sa.Table)
        and word in t.name.lower()
        and ("oauth" in t.name.lower() or "mcp" in t.name.lower())
    ]
    assert len(found) == 1, f"expected one MCP OAuth '{word}' table, found {found}"
    return found[0]


def _value(table, column):
    name = column.name.lower()
    # Respect CHECK (col IN ('a', ...)) constraints.
    for constraint in table.constraints:
        if isinstance(constraint, sa.CheckConstraint):
            match = re.search(
                rf"\b{name}\b\s+IN\s*\(\s*'([^']*)'", str(constraint.sqltext), re.I
            )
            if match:
                return match.group(1)
    kind = column.type
    if isinstance(kind, sa.Boolean):
        return False
    if isinstance(kind, sa.Integer):
        return next(_seq)
    if isinstance(kind, sa.DateTime):
        return datetime.datetime(2999, 1, 1)
    if isinstance(kind, sa.JSON):
        return []
    if name.endswith("_json") or "uris" in name:
        return "[]"
    if "expires" in name:
        return FUTURE
    if name.endswith("_at"):
        return EARLIER
    return f"{name}-{next(_seq)}"


def _row(table, **overrides):
    row = {}
    for column in table.columns:
        if column.nullable and "expires" not in column.name:
            row[column.name] = None
        else:
            row[column.name] = _value(table, column)
    row.update(overrides)
    return row


class Env:
    def __init__(self, store, grants, tokens):
        self.store = store
        self.grants = grants
        self.tokens = tokens

    def add_grant(self):
        row = _row(self.grants)
        key = list(self.grants.primary_key.columns)[0].name
        with self.store.transaction() as conn:
            self.store.insert_grant(row, conn)
        return row[key]

    def add_token(self, grant_id):
        row = _row(self.tokens, grant_id=grant_id)
        with self.store.transaction() as conn:
            self.store.insert_token(row, conn)
        return row["token_hash"]

    def live_count(self):
        return len(self.store.list_live_grants())


@pytest.fixture
def env():
    grants = _find_table("grant")
    tokens = _find_table("token")
    clients = _find_table("client")
    engine = sa.create_engine("sqlite://", poolclass=StaticPool)

    # Safety net: revoke_all is destructive, so no other engine may run SQL.
    def guard(conn, *args):
        if conn.engine is not engine:
            raise RuntimeError("blocked SQL against a non-test database")

    sa.event.listen(sa.engine.Engine, "before_cursor_execute", guard)
    try:
        grants.metadata.create_all(engine, tables=[clients, grants, tokens])
        store = McpOAuthStore()

        @contextlib.contextmanager
        def transaction():
            with engine.begin() as conn:
                yield conn

        store.transaction = transaction
        yield Env(store, grants, tokens)
    finally:
        sa.event.remove(sa.engine.Engine, "before_cursor_execute", guard)
        engine.dispose()


def test_empty_database_returns_zero(env):
    # 0 grants and 0 tokens, so any count of affected items is 0
    assert env.store.revoke_all("admin", NOW) == 0


def test_empty_database_with_caller_connection_returns_zero(env):
    with env.store.transaction() as conn:
        # 0 grants and 0 tokens -> 0
        assert env.store.revoke_all("admin", NOW, conn) == 0


def test_revokes_every_live_grant(env):
    ids = [env.add_grant() for _ in range(3)]
    for grant_id in ids:
        env.add_token(grant_id)
    # 3 inserted, none revoked
    assert env.live_count() == 3
    env.store.revoke_all("admin", NOW)
    # 3 live - 3 revoked = 0
    assert env.live_count() == 0


def test_revokes_live_grant_without_tokens(env):
    env.add_grant()
    env.store.revoke_all("admin", NOW)
    # 1 live - 1 revoked = 0
    assert env.live_count() == 0


def test_deletes_every_token_including_several_per_grant(env):
    first, second = env.add_grant(), env.add_grant()
    hashes = [env.add_token(first), env.add_token(first), env.add_token(second)]
    assert all(env.store.get_token(h) is not None for h in hashes)
    env.store.revoke_all("admin", NOW)
    # 3 tokens - 3 deleted = none retrievable
    assert [env.store.get_token(h) for h in hashes] == [None, None, None]


def test_deletes_token_of_already_revoked_grant(env):
    grant_id = env.add_grant()
    with env.store.transaction() as conn:
        env.store.revoke_grant(grant_id, "user", EARLIER, conn)
    # added after revocation so that it is certainly still present
    token_hash = env.add_token(grant_id)
    env.store.revoke_all("admin", NOW)
    # "every token" includes this one
    assert env.store.get_token(token_hash) is None


def test_already_revoked_grant_is_left_as_it_was(env):
    old, live = env.add_grant(), env.add_grant()
    with env.store.transaction() as conn:
        env.store.revoke_grant(old, "user", EARLIER, conn)
    before = env.store.get_grant(old)
    env.store.revoke_all("admin", NOW)
    # only live grants are revoked, so the old record is not revoked again
    assert env.store.get_grant(old) == before
    # 1 live - 1 revoked = 0
    assert env.live_count() == 0


def test_caller_connection_applies_changes(env):
    grant_id = env.add_grant()
    token_hash = env.add_token(grant_id)
    with env.store.transaction() as conn:
        env.store.revoke_all("admin", NOW, conn)
        # deleted as seen from the same connection
        assert env.store.get_token(token_hash, conn) is None
    # 1 live - 1 revoked = 0 after commit
    assert env.live_count() == 0


def test_second_call_finds_nothing(env):
    env.add_token(env.add_grant())
    env.store.revoke_all("admin", NOW)
    # first call left 0 live grants and 0 tokens -> 0
    assert env.store.revoke_all("admin", NOW) == 0


# NOT SETTLED: the meaning of the returned int is not stated; does it count grants revoked, tokens deleted, or both together?
# NOT SETTLED: "live" is not defined for expired grants; should an unrevoked but expired grant be revoked and counted?
