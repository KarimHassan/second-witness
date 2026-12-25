import uuid

import pytest

from akkudoktoreos.core.database import SQLiteDatabase

KEYS = [b"a", b"b", b"c", b"d", b"e"]


def _unique_namespace():
    # A fresh namespace keeps counts independent of anything already stored.
    return f"count_test_{uuid.uuid4().hex}"


@pytest.fixture
def db(tmp_path, monkeypatch):
    # Redirect EOS directories to a temporary location.
    monkeypatch.setenv("EOS_DIR", str(tmp_path))
    monkeypatch.setenv("EOS_CONFIG_DIR", str(tmp_path))
    database = SQLiteDatabase()
    namespace = _unique_namespace()
    database.open(namespace=namespace)
    yield database
    database.close()


@pytest.fixture
def filled(db):
    namespace = _unique_namespace()
    db.save_records([(key, b"value-" + key) for key in KEYS], namespace=namespace)
    yield db, namespace
    db.delete_records(KEYS, namespace=namespace)


def test_empty_namespace_counts_zero(db):
    # No records saved: 0
    assert db.count_records(namespace=_unique_namespace()) == 0


def test_no_bounds_counts_all_records(filled):
    db, namespace = filled
    # a, b, c, d, e = 5
    assert db.count_records(namespace=namespace) == 5


def test_start_key_is_inclusive(filled):
    db, namespace = filled
    # [b, ...) = b, c, d, e = 4
    assert db.count_records(start_key=b"b", namespace=namespace) == 4


def test_end_key_is_exclusive(filled):
    db, namespace = filled
    # [..., d) = a, b, c = 3
    assert db.count_records(end_key=b"d", namespace=namespace) == 3


def test_both_bounds_are_half_open(filled):
    db, namespace = filled
    # [b, d) = b, c = 2
    assert db.count_records(b"b", b"d", namespace=namespace) == 2


def test_equal_bounds_give_empty_interval(filled):
    db, namespace = filled
    # [c, c) contains nothing = 0
    assert db.count_records(b"c", b"c", namespace=namespace) == 0


def test_bounds_between_stored_keys(filled):
    db, namespace = filled
    # [a0, c0): b"a" < b"a0"; included are b, c = 2
    assert db.count_records(b"a0", b"c0", namespace=namespace) == 2


def test_range_beyond_all_keys(filled):
    db, namespace = filled
    # All keys are below b"x", so [x, z) = 0
    assert db.count_records(b"x", b"z", namespace=namespace) == 0


def test_adjacent_ranges_add_up_to_total(filled):
    db, namespace = filled
    # [..., c) = a, b = 2
    assert db.count_records(end_key=b"c", namespace=namespace) == 2
    # [c, ...) = c, d, e = 3
    assert db.count_records(start_key=b"c", namespace=namespace) == 3


def test_keys_are_compared_as_bytes(db):
    namespace = _unique_namespace()
    keys = [b"1", b"10", b"2", b"\x00", b"\xff"]
    db.save_records([(key, b"v") for key in keys], namespace=namespace)
    # Byte order: 00 < "1" < "10" < "2" < ff
    # ["1", "2") = "1", "10" = 2
    assert db.count_records(b"1", b"2", namespace=namespace) == 2
    # ["2", ...) = "2", ff = 2
    assert db.count_records(start_key=b"2", namespace=namespace) == 2
    db.delete_records(keys, namespace=namespace)


def test_metadata_is_not_counted_in_empty_namespace(db):
    namespace = _unique_namespace()
    db.set_metadata(b"meta", namespace=namespace)
    # Only metadata stored: 0 records
    assert db.count_records(namespace=namespace) == 0


def test_metadata_is_not_counted_with_records(filled):
    db, namespace = filled
    db.set_metadata(b"meta", namespace=namespace)
    # 5 records + metadata (excluded) = 5
    assert db.count_records(namespace=namespace) == 5
    # Wide range: still only the 5 records
    assert db.count_records(b"\x00", b"\xff" * 32, namespace=namespace) == 5


def test_namespaces_are_counted_separately(filled):
    db, namespace = filled
    other = _unique_namespace()
    db.save_records([(b"b", b"1"), (b"z", b"2")], namespace=other)
    # First namespace keeps 5, the other has b and z = 2
    assert db.count_records(namespace=namespace) == 5
    assert db.count_records(namespace=other) == 2
    db.delete_records([b"b", b"z"], namespace=other)


def test_default_namespace_is_used_when_omitted(db):
    db.save_records([(b"a", b"1"), (b"b", b"2"), (b"c", b"3")])
    # 3 records in the default namespace set by open()
    assert db.count_records() == 3
    # [b, ...) = b, c = 2
    assert db.count_records(start_key=b"b") == 2
    db.delete_records([b"a", b"b", b"c"])


def test_replaced_record_is_counted_once(filled):
    db, namespace = filled
    db.save_records([(b"c", b"new")], namespace=namespace)
    # Replacing c adds no record: 5
    assert db.count_records(namespace=namespace) == 5


def test_deleted_records_are_not_counted(filled):
    db, namespace = filled
    db.delete_records([b"b", b"d"], namespace=namespace)
    # 5 - 2 = 3 (a, c, e)
    assert db.count_records(namespace=namespace) == 3
    # [b, e) = c = 1
    assert db.count_records(b"b", b"e", namespace=namespace) == 1
