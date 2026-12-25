import time

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from backend.db.email_snapshot_store import EmailSnapshotStore


def make_store():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    return EmailSnapshotStore(engine=engine)


def stash_in_order(store, ids):
    # Oldest first. The pause keeps the stash times distinct.
    for message_id in ids:
        store.stash({"message_id": message_id, "subject": "subject " + message_id})
        time.sleep(0.02)


def surviving(store, ids):
    return [i for i in ids if store.get(i) is not None]


@pytest.mark.parametrize(
    "keep, expected_removed, expected_left",
    [
        (0, 5, []),                             # 5 - 0 = 5 removed
        (1, 4, ["e"]),                          # 5 - 1 = 4 removed
        (3, 2, ["c", "d", "e"]),                # 5 - 3 = 2 removed
        (5, 0, ["a", "b", "c", "d", "e"]),      # 5 - 5 = 0 removed
        (9, 0, ["a", "b", "c", "d", "e"]),      # max(5 - 9, 0) = 0 removed
    ],
)
def test_prune_keeps_the_newest_unreferenced_rows(keep, expected_removed, expected_left):
    store = make_store()
    ids = ["a", "b", "c", "d", "e"]
    stash_in_order(store, ids)

    assert store.prune_unreferenced(keep) == expected_removed
    assert surviving(store, ids) == expected_left


def test_prune_orders_by_stash_time_not_message_id():
    store = make_store()
    ids = ["z", "m", "a"]  # z is oldest, a is newest
    stash_in_order(store, ids)

    assert store.prune_unreferenced(1) == 2  # 3 - 1 = 2
    assert surviving(store, ids) == ["a"]


def test_prune_never_deletes_referenced_rows():
    store = make_store()
    ids = ["r1", "r2", "u1", "u2", "u3"]
    stash_in_order(store, ids)
    store.promote("r1")
    store.promote("r2")

    assert store.prune_unreferenced(1) == 2  # unreferenced: 3 - 1 = 2
    assert surviving(store, ids) == ["r1", "r2", "u3"]


def test_prune_zero_leaves_only_referenced_rows():
    store = make_store()
    ids = ["a", "b", "c"]
    stash_in_order(store, ids)
    store.promote("b")

    assert store.prune_unreferenced(0) == 2  # 3 total - 1 referenced = 2
    assert surviving(store, ids) == ["b"]


def test_prune_after_double_promote_still_protects_row():
    store = make_store()
    stash_in_order(store, ["a"])
    store.promote("a")
    store.promote("a")

    assert store.prune_unreferenced(0) == 0  # 1 total - 1 referenced = 0
    assert store.get("a") is not None


def test_prune_second_call_removes_nothing():
    store = make_store()
    ids = ["a", "b", "c", "d"]
    stash_in_order(store, ids)

    assert store.prune_unreferenced(2) == 2  # 4 - 2 = 2
    assert store.prune_unreferenced(2) == 0  # 2 - 2 = 0
    assert surviving(store, ids) == ["c", "d"]


def test_prune_restash_does_not_replace_first_snapshot():
    store = make_store()
    stash_in_order(store, ["a", "b"])
    store.stash({"message_id": "a", "subject": "changed"})

    assert store.get("a")["subject"] == "subject a"  # first seen wins
    assert store.prune_unreferenced(2) == 0  # 2 distinct ids - 2 = 0

# NOT SETTLED: whether `keep` counts only unreferenced rows or the newest rows overall, when referenced rows are among the newest; should newer referenced rows use up `keep` slots?
# NOT SETTLED: who sets `stashed_at` (these tests assume `stash` does) and whether a re-stash refreshes it; does a re-stashed message keep its original place in the pruning order?
