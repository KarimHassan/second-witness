import time

import numpy as np
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.pool import StaticPool

from backend.db.email_snapshot_store import EmailSnapshotStore


@pytest.fixture
def engine():
    eng = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    yield eng
    eng.dispose()


@pytest.fixture
def store(engine):
    return EmailSnapshotStore(engine=engine)


def _stash_in_order(store, ids):
    """Stash oldest first, pausing so that each stash time is distinct."""
    for message_id in ids:
        store.stash({"message_id": message_id})
        time.sleep(0.02)


def _surviving(store, ids):
    return [message_id for message_id in ids if store.get(message_id) is not None]


@pytest.mark.parametrize("keep", [0, 1, 3, 4])
def test_keeps_only_the_newest_unreferenced_rows(store, keep):
    ids = ["m0", "m1", "m2", "m3", "m4"]
    _stash_in_order(store, ids)

    removed = store.prune_unreferenced(keep)

    assert removed == 5 - keep  # 5 rows - keep newest
    np.testing.assert_array_equal(
        np.array(_surviving(store, ids), dtype=str),
        np.array(ids[5 - keep:], dtype=str),  # the last `keep` stashed
    )


@pytest.mark.parametrize("keep", [3, 10])
def test_removes_nothing_when_keep_covers_all_rows(store, keep):
    ids = ["a", "b", "c"]
    _stash_in_order(store, ids)

    assert store.prune_unreferenced(keep) == 0  # max(3 - keep, 0) = 0
    assert _surviving(store, ids) == ids


def test_referenced_rows_survive_keep_zero(store):
    ids = ["r0", "u0", "r1", "u1", "u2"]
    _stash_in_order(store, ids)
    assert store.promote("r0")
    store.promote("r1")

    assert store.prune_unreferenced(0) == 3  # 5 rows - 2 referenced
    assert _surviving(store, ids) == ["r0", "r1"]


def test_old_referenced_rows_are_never_touched(store):
    # Referenced rows are the oldest, so the newest rows are all unreferenced.
    ids = ["r0", "r1", "u0", "u1", "u2", "u3"]
    _stash_in_order(store, ids)
    store.promote("r0")
    store.promote("r1")

    assert store.prune_unreferenced(2) == 2  # 4 unreferenced - 2 kept
    assert _surviving(store, ids) == ["r0", "r1", "u2", "u3"]


def test_second_prune_removes_nothing(store):
    ids = ["a", "b", "c", "d"]
    _stash_in_order(store, ids)

    assert store.prune_unreferenced(2) == 2  # 4 - 2
    assert store.prune_unreferenced(2) == 0  # 2 - 2
    assert _surviving(store, ids) == ["c", "d"]


def test_restash_does_not_make_a_row_newer(store):
    ids = ["a", "b", "c"]
    _stash_in_order(store, ids)
    # First-seen-wins: the original snapshot of "a" stays, so it is still oldest.
    store.stash({"message_id": "a"})

    assert store.prune_unreferenced(2) == 1  # 3 distinct ids - 2 kept
    assert _surviving(store, ids) == ["b", "c"]


def test_bulk_delete_commits_once(store, engine):
    _stash_in_order(store, ["a", "b", "c", "d"])
    commits = []

    def record_commit(conn):
        commits.append(1)

    event.listen(engine, "commit", record_commit)
    try:
        removed = store.prune_unreferenced(1)
    finally:
        event.remove(engine, "commit", record_commit)

    assert removed == 3  # 4 - 1
    assert len(commits) == 1  # ONE transaction for all 3 deletes


# NOT SETTLED: whether referenced rows newer than unreferenced ones use up places in `keep`; is "the most recent keep" counted over unreferenced rows only or over all rows?
# NOT SETTLED: who sets `stashed_at` (these tests supply only message_id and assume stash records the time); does stash assign it, or must the caller provide it, and in what type?
