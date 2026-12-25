import uuid
from pathlib import Path

import numpy as np
import pytest

from akkudoktoreos.core.database import SQLiteDatabase

KEYS = [b"b", b"d", b"f", b"h", b"j"]


def _ns():
    # A unique namespace keeps each test independent of any other stored data.
    return "count-test-" + uuid.uuid4().hex


def _records(keys):
    return [(key, b"value-" + key) for key in keys]


@pytest.fixture
def db():
    database = SQLiteDatabase()
    database.close()
    database.db_file = Path(":memory:")  # in-memory SQLite, no file needed
    database.open()
    yield database
    database.close()


@pytest.fixture
def filled(db):
    ns = _ns()
    db.save_records(_records(KEYS), namespace=ns)
    return db, ns


def test_count_without_bounds_counts_all_records(filled):
    db, ns = filled
    # b, d, f, h, j = 5
    assert db.count_records(namespace=ns) == 5


@pytest.mark.parametrize(
    "start_key, end_key, expected",
    [
        (b"d", b"h", 2),  # d, f (h excluded)
        (b"c", b"g", 2),  # d, f
        (b"b", b"j", 4),  # b, d, f, h (j excluded)
        (b"a", b"z", 5),  # b, d, f, h, j
        (b"d", b"e", 1),  # d
        (b"c", b"d", 0),  # d excluded, nothing else in range
        (b"d", b"d", 0),  # [d, d) is empty
        (b"k", b"z", 0),  # all keys are below k
        (b"h", b"d", 0),  # start above end: empty interval
    ],
)
def test_count_uses_half_open_interval(filled, start_key, end_key, expected):
    db, ns = filled
    assert db.count_records(start_key, end_key, namespace=ns) == expected


@pytest.mark.parametrize(
    "start_key, expected",
    [
        (b"a", 5),  # b, d, f, h, j
        (b"f", 3),  # f, h, j (start included)
        (b"g", 2),  # h, j
        (b"j", 1),  # j
        (b"k", 0),  # none
    ],
)
def test_count_with_only_start_key(filled, start_key, expected):
    db, ns = filled
    assert db.count_records(start_key=start_key, namespace=ns) == expected


@pytest.mark.parametrize(
    "end_key, expected",
    [
        (b"a", 0),  # none
        (b"b", 0),  # b excluded
        (b"f", 2),  # b, d
        (b"g", 3),  # b, d, f
        (b"z", 5),  # b, d, f, h, j
    ],
)
def test_count_with_only_end_key(filled, end_key, expected):
    db, ns = filled
    assert db.count_records(end_key=end_key, namespace=ns) == expected


def test_count_empty_namespace_is_zero(db):
    # no records saved = 0
    assert db.count_records(namespace=_ns()) == 0


def test_count_excludes_metadata(filled):
    db, ns = filled
    db.set_metadata(b"meta", namespace=ns)
    # 5 records + 1 metadata entry, metadata excluded = 5
    assert db.count_records(namespace=ns) == 5


def test_count_metadata_only_namespace_is_zero(db):
    ns = _ns()
    db.set_metadata(b"meta", namespace=ns)
    # 0 records + 1 metadata entry, metadata excluded = 0
    assert db.count_records(namespace=ns) == 0


def test_count_is_isolated_between_namespaces(filled):
    db, ns = filled
    other = _ns()
    db.save_records(_records([b"c", b"d"]), namespace=other)
    # first namespace: b, d, f, h, j = 5
    assert db.count_records(namespace=ns) == 5
    # other namespace: c, d = 2
    assert db.count_records(namespace=other) == 2
    # first namespace in [c, e): d = 1
    assert db.count_records(b"c", b"e", namespace=ns) == 1


def test_count_replaced_record_only_once(filled):
    db, ns = filled
    db.save_records([(b"d", b"new-value")], namespace=ns)
    # 5 keys, d replaced rather than added = 5
    assert db.count_records(namespace=ns) == 5


def test_count_reflects_deletion(filled):
    db, ns = filled
    db.delete_records([b"d", b"h"], namespace=ns)
    # 5 - 2 = 3
    assert db.count_records(namespace=ns) == 3
    # [c, i) now holds only f = 1
    assert db.count_records(b"c", b"i", namespace=ns) == 1


def test_count_orders_keys_bytewise(db):
    ns = _ns()
    db.save_records(_records([b"a", b"aa", b"ab", b"b", b"\x7f", b"\x80", b"\xff"]), namespace=ns)
    # [a, b): a, aa, ab = 3
    assert db.count_records(b"a", b"b", namespace=ns) == 3
    # [aa, ab): aa = 1
    assert db.count_records(b"aa", b"ab", namespace=ns) == 1
    # from 0x80 upward: 0x80, 0xff = 2
    assert db.count_records(start_key=b"\x80", namespace=ns) == 2


def test_count_uses_default_namespace_from_open(db):
    ns = _ns()
    db.close()
    db.open(namespace=ns)
    db.save_records(_records(KEYS))
    # 5 records saved to the default namespace = 5
    assert db.count_records() == 5
    # [d, h): d, f = 2
    assert db.count_records(b"d", b"h") == 2


def test_count_many_records(db):
    ns = _ns()
    keys = [int(i).to_bytes(4, "big") for i in np.arange(1000)]
    db.save_records(_records(keys), namespace=ns)
    # indices 0..999 = 1000
    assert db.count_records(namespace=ns) == 1000
    # [100, 900): 900 - 100 = 800
    assert db.count_records(keys[100], keys[900], namespace=ns) == 800

# NOT SETTLED: namespace=None when open() set no default namespace could mean all namespaces or only un-namespaced records; which should be counted?
