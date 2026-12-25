import numpy as np
import pytest

from akkudoktoreos.core.database import LMDBDatabase


def key(i):
    # Fixed-width big-endian keys, so byte order equals integer order.
    return int(i).to_bytes(8, "big")


def records(ints):
    return [(key(i), b"value-%d" % int(i)) for i in ints]


@pytest.fixture
def db(tmp_path):
    database = LMDBDatabase(storage_path=tmp_path, map_size=32 * 1024 * 1024)
    database.open()
    yield database
    database.close()


@pytest.fixture
def filled(db):
    # Keys 10, 20, 30, 40, 50
    db.save_records(records([10, 20, 30, 40, 50]))
    return db


def test_empty_database_counts_zero(db):
    assert db.count_records() == 0  # no records saved


def test_count_all_without_bounds(filled):
    assert filled.count_records() == 5  # {10,20,30,40,50}


def test_start_key_is_inclusive(filled):
    assert filled.count_records(start_key=key(30)) == 3  # {30,40,50}


def test_end_key_is_exclusive(filled):
    assert filled.count_records(end_key=key(30)) == 2  # {10,20}


def test_half_open_range_on_existing_keys(filled):
    assert filled.count_records(key(20), key(40)) == 2  # {20,30}


def test_bounds_between_existing_keys(filled):
    assert filled.count_records(key(15), key(45)) == 3  # {20,30,40}


def test_bounds_wider_than_data(filled):
    assert filled.count_records(key(0), key(100)) == 5  # all 5


def test_start_above_all_keys(filled):
    assert filled.count_records(start_key=key(51)) == 0  # none >= 51


def test_end_below_all_keys(filled):
    assert filled.count_records(end_key=key(10)) == 0  # none < 10


def test_equal_bounds_give_empty_interval(filled):
    assert filled.count_records(key(30), key(30)) == 0  # [30,30) is empty


def test_single_record_interval(filled):
    assert filled.count_records(key(30), key(31)) == 1  # {30}


def test_adjacent_intervals_partition_total(filled):
    left = filled.count_records(end_key=key(30))  # {10,20} = 2
    right = filled.count_records(start_key=key(30))  # {30,40,50} = 3
    assert left + right == 5  # 2 + 3


def test_metadata_is_excluded_in_default_namespace(filled):
    filled.set_metadata(b"meta")
    assert filled.count_records() == 5  # 5 records, metadata not counted


def test_metadata_only_counts_zero(db):
    db.set_metadata(b"meta")
    assert db.count_records() == 0  # 0 records, metadata not counted


def test_metadata_is_excluded_in_named_namespace(db):
    db.open(namespace="alpha")
    db.save_records(records([1, 2, 3]), namespace="alpha")
    db.set_metadata(b"meta", namespace="alpha")
    assert db.count_records(namespace="alpha") == 3  # {1,2,3}


def test_named_namespaces_are_counted_separately(db):
    db.open(namespace="alpha")
    db.open(namespace="beta")
    db.save_records(records([1, 2, 3]), namespace="alpha")
    db.save_records(records([1, 2, 3, 4, 5, 6, 7]), namespace="beta")
    assert db.count_records(namespace="alpha") == 3  # {1,2,3}
    assert db.count_records(namespace="beta") == 7  # {1..7}
    assert db.count_records(key(2), key(5), namespace="alpha") == 2  # {2,3}
    assert db.count_records(key(2), key(5), namespace="beta") == 3  # {2,3,4}


def test_default_namespace_does_not_count_other_namespaces(db):
    db.save_records(records([10, 20]))
    db.open(namespace="alpha")
    db.save_records(records([1, 2, 3]), namespace="alpha")
    assert db.count_records() == 2  # only {10,20} are in the default namespace


def test_count_reflects_deletion(filled):
    filled.delete_records([key(20), key(40)])
    assert filled.count_records() == 3  # 5 - 2
    assert filled.count_records(key(20), key(41)) == 1  # {30}


def test_overwriting_a_key_does_not_add_a_record(filled):
    filled.save_records([(key(30), b"new")])
    assert filled.count_records() == 5  # key 30 already present


def test_random_ranges_match_numpy(db):
    rng = np.random.default_rng(1234)
    ints = rng.choice(10_000, size=500, replace=False)
    db.save_records(records(ints))
    db.set_metadata(b"meta")
    for _ in range(50):
        lo, hi = np.sort(rng.integers(0, 10_001, size=2))
        expected = int(np.sum((ints >= lo) & (ints < hi)))  # number of keys in [lo, hi)
        assert db.count_records(key(lo), key(hi)) == expected
