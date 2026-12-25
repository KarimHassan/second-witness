import os
import tempfile
import uuid

# Point EOS at a throwaway directory so that no real user data is touched.
_TMP_DIR = tempfile.mkdtemp(prefix="eos_count_records_")
os.environ["EOS_DIR"] = _TMP_DIR
os.environ["EOS_CONFIG_DIR"] = _TMP_DIR

import numpy as np
import pytest

from akkudoktoreos.core.database import SQLiteDatabase

KEYS = [b"a", b"b", b"c", b"d", b"e"]


def _unique_namespace():
    return "count_" + uuid.uuid4().hex


@pytest.fixture
def make_namespace():
    """Open a database and hand out fresh namespaces that are emptied afterwards."""
    db = SQLiteDatabase()
    db.open()
    used = []

    def _make(keys=()):
        namespace = _unique_namespace()
        used.append(namespace)
        if keys:
            db.save_records([(key, b"value") for key in keys], namespace=namespace)
        return db, namespace

    yield _make

    for namespace in used:
        stored = [key for key, _ in db.iterate_records(namespace=namespace)]
        if stored:
            db.delete_records(stored, namespace=namespace)
    db.close()


def test_empty_namespace_counts_zero(make_namespace):
    db, ns = make_namespace()
    assert db.count_records(namespace=ns) == 0  # no records saved -> 0


def test_no_bounds_counts_all_records(make_namespace):
    db, ns = make_namespace(KEYS)
    assert db.count_records(namespace=ns) == 5  # a, b, c, d, e -> 5


def test_start_key_is_inclusive(make_namespace):
    db, ns = make_namespace(KEYS)
    assert db.count_records(start_key=b"b", namespace=ns) == 4  # b, c, d, e -> 4


def test_end_key_is_exclusive(make_namespace):
    db, ns = make_namespace(KEYS)
    assert db.count_records(end_key=b"d", namespace=ns) == 3  # a, b, c -> 3


def test_both_bounds_are_half_open(make_namespace):
    db, ns = make_namespace(KEYS)
    result = db.count_records(start_key=b"b", end_key=b"d", namespace=ns)
    assert result == 2  # b, c (d excluded) -> 2


def test_equal_bounds_give_empty_interval(make_namespace):
    db, ns = make_namespace(KEYS)
    result = db.count_records(start_key=b"c", end_key=b"c", namespace=ns)
    assert result == 0  # [c, c) contains nothing -> 0


def test_reversed_bounds_give_empty_interval(make_namespace):
    db, ns = make_namespace(KEYS)
    result = db.count_records(start_key=b"d", end_key=b"b", namespace=ns)
    assert result == 0  # no key is >= d and < b -> 0


def test_bounds_need_not_be_existing_keys(make_namespace):
    db, ns = make_namespace([b"10", b"20", b"30", b"40"])
    result = db.count_records(start_key=b"15", end_key=b"35", namespace=ns)
    assert result == 2  # 20, 30 -> 2


def test_bounds_outside_stored_keys(make_namespace):
    db, ns = make_namespace(KEYS)
    result = db.count_records(start_key=b"0", end_key=b"z", namespace=ns)
    assert result == 5  # all of a..e lie in [0, z) -> 5


def test_prefix_keys_are_ordered_bytewise(make_namespace):
    db, ns = make_namespace([b"a", b"aa", b"ab", b"b"])
    result = db.count_records(start_key=b"a", end_key=b"b", namespace=ns)
    assert result == 3  # a, aa, ab (b excluded) -> 3


def test_binary_keys_with_zero_and_high_bytes(make_namespace):
    db, ns = make_namespace([b"\x00", b"\x00\x01", b"\x7f", b"\x80", b"\xff"])
    result = db.count_records(start_key=b"\x00\x01", end_key=b"\x80", namespace=ns)
    assert result == 2  # 00 01, 7f (80 excluded) -> 2


def test_matches_reference_count_for_many_keys(make_namespace):
    values = np.arange(0, 300, 3)  # 0, 3, ..., 297 -> 100 values
    db, ns = make_namespace([int(v).to_bytes(4, "big") for v in values])
    result = db.count_records(
        start_key=(30).to_bytes(4, "big"),
        end_key=(150).to_bytes(4, "big"),
        namespace=ns,
    )
    assert result == 40  # (150 - 30) / 3 = 40 multiples of 3 in [30, 150)


def test_metadata_is_not_counted(make_namespace):
    db, ns = make_namespace(KEYS)
    db.set_metadata(b"meta", namespace=ns)
    assert db.count_records(namespace=ns) == 5  # 5 records + metadata excluded -> 5


def test_metadata_only_namespace_counts_zero(make_namespace):
    db, ns = make_namespace()
    db.set_metadata(b"meta", namespace=ns)
    assert db.count_records(namespace=ns) == 0  # 0 records, metadata excluded -> 0


def test_other_namespaces_are_not_counted(make_namespace):
    db, first = make_namespace(KEYS)
    _, second = make_namespace([b"a", b"x"])
    assert db.count_records(namespace=first) == 5  # a..e -> 5
    assert db.count_records(namespace=second) == 2  # a, x -> 2


def test_replaced_record_is_counted_once(make_namespace):
    db, ns = make_namespace(KEYS)
    db.save_records([(b"c", b"new value")], namespace=ns)
    assert db.count_records(namespace=ns) == 5  # c replaced, not added -> 5


def test_deleted_records_are_not_counted(make_namespace):
    db, ns = make_namespace(KEYS)
    db.delete_records([b"b", b"d"], namespace=ns)
    assert db.count_records(namespace=ns) == 3  # 5 - 2 = 3


def test_default_namespace_from_open_is_used():
    namespace = _unique_namespace()
    db = SQLiteDatabase()
    db.open(namespace=namespace)
    try:
        db.save_records([(b"a", b"1"), (b"b", b"2")])
        assert db.count_records() == 2  # a, b in the default namespace -> 2
        assert db.count_records(namespace=namespace) == 2  # same namespace -> 2
    finally:
        db.delete_records([b"a", b"b"])
        db.close()
