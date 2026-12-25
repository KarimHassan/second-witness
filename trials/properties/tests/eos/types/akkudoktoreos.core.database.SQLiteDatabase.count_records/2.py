import os
import tempfile
import uuid

# Point EOS at a throwaway directory so no real user data is read or written.
_TMP_DIR = tempfile.mkdtemp(prefix="eos_count_records_")
os.environ["EOS_DIR"] = _TMP_DIR
os.environ["EOS_CONFIG_DIR"] = _TMP_DIR

import numpy as np
import pytest

from akkudoktoreos.core.database import SQLiteDatabase


def _unique_namespace() -> str:
    return "ns_" + uuid.uuid4().hex


@pytest.fixture
def namespace():
    return _unique_namespace()


@pytest.fixture
def db(namespace):
    database = SQLiteDatabase()
    database.open(namespace=namespace)
    yield database
    database.close()


KEYS = [b"a", b"b", b"c", b"d", b"e"]


def _fill(database, keys, namespace=None):
    database.save_records([(key, b"value-" + key) for key in keys], namespace=namespace)


def test_empty_namespace_counts_zero(db):
    # no records saved -> 0
    assert db.count_records() == 0


def test_unbounded_counts_all_records(db):
    _fill(db, KEYS)
    # a, b, c, d, e -> 5
    assert db.count_records() == 5


def test_start_key_is_inclusive(db):
    _fill(db, KEYS)
    # keys >= b: b, c, d, e -> 4
    assert db.count_records(start_key=b"b") == 4


def test_end_key_is_exclusive(db):
    _fill(db, KEYS)
    # keys < d: a, b, c -> 3
    assert db.count_records(end_key=b"d") == 3


def test_both_bounds_form_half_open_interval(db):
    _fill(db, KEYS)
    # [b, d): b, c -> 2
    assert db.count_records(start_key=b"b", end_key=b"d") == 2


def test_bounds_need_not_be_existing_keys(db):
    _fill(db, [b"b", b"d", b"f", b"h"])
    # [c, g): d, f -> 2
    assert db.count_records(start_key=b"c", end_key=b"g") == 2


def test_equal_bounds_count_zero(db):
    _fill(db, KEYS)
    # [c, c) holds no key -> 0
    assert db.count_records(start_key=b"c", end_key=b"c") == 0


def test_range_outside_data_counts_zero(db):
    _fill(db, KEYS)
    # [x, z) holds none of a..e -> 0
    assert db.count_records(start_key=b"x", end_key=b"z") == 0


def test_range_covering_all_data(db):
    _fill(db, KEYS)
    # [0, z) holds a..e -> 5
    assert db.count_records(start_key=b"0", end_key=b"z") == 5


def test_prefix_keys_follow_byte_order(db):
    _fill(db, [b"a", b"a\x00", b"aa", b"b"])
    # [a, b): a, a\x00, aa -> 3
    assert db.count_records(start_key=b"a", end_key=b"b") == 3


def test_high_bytes_are_compared_unsigned(db):
    _fill(db, [b"\x00", b"\x7f", b"\x80", b"\xff"])
    # keys >= 0x80: 0x80, 0xff -> 2
    assert db.count_records(start_key=b"\x80") == 2
    # keys < 0x80: 0x00, 0x7f -> 2
    assert db.count_records(end_key=b"\x80") == 2


def test_metadata_is_excluded_from_empty_namespace(db):
    db.set_metadata(b"meta")
    # metadata is not a record -> 0
    assert db.count_records() == 0


def test_metadata_is_excluded_alongside_records(db):
    _fill(db, KEYS)
    db.set_metadata(b"meta")
    # 5 records + metadata, metadata excluded -> 5
    assert db.count_records() == 5


def test_replaced_record_is_counted_once(db):
    _fill(db, KEYS)
    db.save_records([(b"c", b"new")])
    # c is replaced, not added -> 5
    assert db.count_records() == 5


def test_deleted_records_are_not_counted(db):
    _fill(db, KEYS)
    db.delete_records([b"b", b"d"])
    # 5 - 2 = 3
    assert db.count_records() == 3


def test_explicit_namespace_is_isolated(db):
    other = _unique_namespace()
    _fill(db, KEYS)
    _fill(db, [b"a", b"z"], namespace=other)
    # default namespace: a..e -> 5
    assert db.count_records() == 5
    # other namespace: a, z -> 2
    assert db.count_records(namespace=other) == 2
    # other namespace, [b, zz): z -> 1
    assert db.count_records(start_key=b"b", end_key=b"zz", namespace=other) == 1


def test_count_matches_half_open_filter_on_random_keys(db):
    rng = np.random.default_rng(1234)
    values = rng.choice(10_000, size=200, replace=False)
    keys = [int(v).to_bytes(4, "big") for v in values]
    _fill(db, keys)
    for _ in range(20):
        low, high = sorted(int(v) for v in rng.integers(0, 10_000, size=2))
        # big-endian fixed width keeps numeric order: count of low <= v < high
        expected = int(np.sum((values >= low) & (values < high)))
        actual = db.count_records(
            start_key=low.to_bytes(4, "big"), end_key=high.to_bytes(4, "big")
        )
        assert actual == expected
