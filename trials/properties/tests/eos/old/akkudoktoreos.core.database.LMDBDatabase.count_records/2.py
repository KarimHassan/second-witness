import uuid

import numpy as np
import pytest

from akkudoktoreos.core.database import LMDBDatabase


@pytest.fixture
def db(tmp_path, monkeypatch):
    # Keep any configuration-derived storage inside the temporary directory too.
    monkeypatch.setenv("EOS_DIR", str(tmp_path))
    monkeypatch.setenv("EOS_CONFIG_DIR", str(tmp_path))
    database = LMDBDatabase(map_size=32 * 1024 * 1024, storage_path=tmp_path)
    database.open()
    yield database
    database.close()


def _new_namespace(db):
    # A unique name isolates each test, even if the backend instance or storage is shared.
    namespace = f"count_{uuid.uuid4().hex}"
    db.open(namespace=namespace)
    return namespace


def _save(db, namespace, keys):
    db.save_records([(key, b"value-" + key) for key in keys], namespace=namespace)


@pytest.fixture
def filled(db):
    namespace = _new_namespace(db)
    # Saved out of order on purpose; sorted order is b, d, f, h, j.
    _save(db, namespace, [b"h", b"b", b"j", b"d", b"f"])
    return db, namespace


def test_empty_namespace_counts_zero(db):
    namespace = _new_namespace(db)
    assert db.count_records(namespace=namespace) == 0  # no records saved


def test_empty_namespace_with_bounds_counts_zero(db):
    namespace = _new_namespace(db)
    assert db.count_records(b"a", b"z", namespace=namespace) == 0  # no records saved


@pytest.mark.parametrize(
    "start_key, end_key, expected",
    [
        (None, None, 5),  # b, d, f, h, j
        (b"d", None, 4),  # d, f, h, j (start included)
        (None, b"h", 3),  # b, d, f (end excluded)
        (b"d", b"h", 2),  # d, f
        (b"c", b"i", 3),  # d, f, h (bounds between keys)
        (b"a", b"z", 5),  # all five lie inside
        (b"b", b"j", 4),  # b, d, f, h
        (b"f", b"g", 1),  # f
        (b"j", None, 1),  # j
        (None, b"b", 0),  # nothing below b
        (b"k", None, 0),  # nothing at or above k
        (b"e", b"f", 0),  # f is the excluded end
        (b"d", b"d", 0),  # [d, d) holds nothing
        (b"h", b"d", 0),  # start above end: empty interval
    ],
)
def test_half_open_range(filled, start_key, end_key, expected):
    db, namespace = filled
    assert db.count_records(start_key, end_key, namespace=namespace) == expected


def test_keyword_bounds(filled):
    db, namespace = filled
    result = db.count_records(start_key=b"d", end_key=b"j", namespace=namespace)
    assert result == 3  # d, f, h


def test_adjacent_ranges_add_up(filled):
    db, namespace = filled
    left = db.count_records(None, b"f", namespace=namespace)
    right = db.count_records(b"f", None, namespace=namespace)
    assert left == 2  # b, d
    assert right == 3  # f, h, j
    assert left + right == 5  # 2 + 3


def test_prefix_keys_use_byte_order(db):
    namespace = _new_namespace(db)
    _save(db, namespace, [b"a", b"aa", b"ab", b"b"])
    assert db.count_records(b"a", b"b", namespace=namespace) == 3  # a, aa, ab
    assert db.count_records(b"aa", None, namespace=namespace) == 3  # aa, ab, b
    assert db.count_records(None, b"aa", namespace=namespace) == 1  # a


def test_high_and_low_bytes(db):
    namespace = _new_namespace(db)
    _save(db, namespace, [b"\x00", b"\x01", b"\x7f", b"\x80", b"\xff", b"\xff\xff"])
    assert db.count_records(namespace=namespace) == 6  # all six keys
    assert db.count_records(b"\x80", None, namespace=namespace) == 3  # 80, ff, ffff
    assert db.count_records(None, b"\x80", namespace=namespace) == 3  # 00, 01, 7f


def test_metadata_only_counts_zero(db):
    namespace = _new_namespace(db)
    db.set_metadata(b"meta", namespace=namespace)
    assert db.count_records(namespace=namespace) == 0  # metadata is not a record


def test_metadata_is_excluded_from_count(filled):
    db, namespace = filled
    db.set_metadata(b"meta", namespace=namespace)
    assert db.count_records(namespace=namespace) == 5  # 5 records + 0 for metadata


@pytest.mark.parametrize(
    "start_key, end_key",
    [
        (b"\x00", None),
        (None, b"\xff" * 16),
        (b"\x00", b"\xff" * 16),
    ],
)
def test_metadata_is_excluded_from_wide_ranges(filled, start_key, end_key):
    db, namespace = filled
    db.set_metadata(b"meta", namespace=namespace)
    assert db.count_records(start_key, end_key, namespace=namespace) == 5  # b, d, f, h, j


def test_namespaces_are_counted_separately(db):
    first = _new_namespace(db)
    second = _new_namespace(db)
    _save(db, first, [b"a", b"b", b"c"])
    _save(db, second, [b"a", b"z"])
    assert db.count_records(namespace=first) == 3  # a, b, c
    assert db.count_records(namespace=second) == 2  # a, z


def test_default_namespace(db):
    named = _new_namespace(db)
    prefix = uuid.uuid4().hex.encode()
    start, end = prefix + b"0", prefix + b"9"
    _save(db, None, [prefix + b"1", prefix + b"2"])
    _save(db, named, [prefix + b"3"])
    assert db.count_records(start, end) == 2  # keys 1 and 2; key 3 is elsewhere
    assert db.count_records(start, end, namespace=named) == 1  # key 3


def test_overwritten_key_counts_once(filled):
    db, namespace = filled
    db.save_records([(b"d", b"new value")], namespace=namespace)
    assert db.count_records(namespace=namespace) == 5  # same five keys


def test_deleted_records_are_not_counted(filled):
    db, namespace = filled
    db.delete_records([b"d", b"h"], namespace=namespace)
    assert db.count_records(namespace=namespace) == 3  # 5 - 2
    assert db.count_records(b"d", b"j", namespace=namespace) == 1  # f


def test_large_random_set_matches_interval_definition(db):
    namespace = _new_namespace(db)
    rng = np.random.default_rng(12345)
    numbers = rng.choice(100_000, size=500, replace=False)
    keys = [int(n).to_bytes(4, "big") for n in numbers]
    _save(db, namespace, keys)
    assert db.count_records(namespace=namespace) == 500  # 500 distinct keys
    for low, high in [(0, 100_000), (10_000, 20_000), (50_000, 50_001), (90_000, 100_000)]:
        # Number of generated integers n with low <= n < high.
        expected = int(np.sum((numbers >= low) & (numbers < high)))
        result = db.count_records(
            low.to_bytes(4, "big"), high.to_bytes(4, "big"), namespace=namespace
        )
        assert result == expected
