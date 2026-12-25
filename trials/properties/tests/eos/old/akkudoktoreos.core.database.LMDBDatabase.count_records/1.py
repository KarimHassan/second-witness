import pytest

from akkudoktoreos.core.database import LMDBDatabase

# Five records; lexicographic byte order is the order listed.
RECORDS = [
    (b"k01", b"v1"),
    (b"k02", b"v2"),
    (b"k03", b"v3"),
    (b"k04", b"v4"),
    (b"k05", b"v5"),
]


@pytest.fixture
def db(tmp_path):
    database = LMDBDatabase(
        storage_path=tmp_path,
        compression=False,
        map_size=16 * 1024 * 1024,
    )
    database.open()
    yield database
    database.close()


@pytest.fixture
def filled(db):
    db.open(namespace="data")
    db.save_records(RECORDS, namespace="data")
    return db


def test_count_empty_namespace_is_zero(db):
    db.open(namespace="data")
    # no records saved -> 0
    assert db.count_records(namespace="data") == 0


def test_count_all_without_bounds(filled):
    # k01, k02, k03, k04, k05 -> 5
    assert filled.count_records(namespace="data") == 5


def test_count_start_is_inclusive(filled):
    # keys >= k03: k03, k04, k05 -> 3
    assert filled.count_records(start_key=b"k03", namespace="data") == 3


def test_count_end_is_exclusive(filled):
    # keys < k03: k01, k02 -> 2
    assert filled.count_records(end_key=b"k03", namespace="data") == 2


def test_count_half_open_range(filled):
    # k02 <= key < k04: k02, k03 -> 2
    assert filled.count_records(b"k02", b"k04", namespace="data") == 2


def test_count_bounds_between_existing_keys(filled):
    # "k015" <= key < "k045": k02, k03, k04 -> 3
    assert filled.count_records(b"k015", b"k045", namespace="data") == 3


def test_count_bounds_outside_all_keys(filled):
    # "a" <= key < "z" covers all 5 keys -> 5
    assert filled.count_records(b"a", b"z", namespace="data") == 5


def test_count_range_above_all_keys(filled):
    # no key >= k06 -> 0
    assert filled.count_records(start_key=b"k06", namespace="data") == 0


def test_count_range_below_all_keys(filled):
    # no key < k00 -> 0
    assert filled.count_records(end_key=b"k00", namespace="data") == 0


def test_count_reversed_bounds_is_empty(filled):
    # no key satisfies k04 <= key < k02 -> 0
    assert filled.count_records(b"k04", b"k02", namespace="data") == 0


def test_count_uses_byte_order(db):
    db.open(namespace="data")
    db.save_records(
        [(b"1", b"a"), (b"10", b"b"), (b"2", b"c"), (b"3", b"d")],
        namespace="data",
    )
    # byte order: "1" < "10" < "2" < "3"; ["1", "2") holds "1", "10" -> 2
    assert db.count_records(b"1", b"2", namespace="data") == 2


def test_count_excludes_metadata(filled):
    filled.set_metadata(b"meta", namespace="data")
    # 5 records + 1 metadata entry - 1 excluded = 5
    assert filled.count_records(namespace="data") == 5


def test_count_metadata_only_namespace_is_zero(db):
    db.open(namespace="data")
    db.set_metadata(b"meta", namespace="data")
    # 0 records; metadata excluded -> 0
    assert db.count_records(namespace="data") == 0


def test_count_wide_range_excludes_metadata(filled):
    filled.set_metadata(b"meta", namespace="data")
    # range from the smallest non-empty key to a very high key: 5 records -> 5
    assert filled.count_records(b"\x00", b"\xff" * 16, namespace="data") == 5


def test_count_is_per_namespace(filled):
    filled.open(namespace="other")
    filled.save_records([(b"k02", b"x"), (b"k09", b"y")], namespace="other")
    # "data" keeps its 5 records
    assert filled.count_records(namespace="data") == 5
    # "other" has k02, k09 -> 2
    assert filled.count_records(namespace="other") == 2
    # "other" within [k01, k05): k02 -> 1
    assert filled.count_records(b"k01", b"k05", namespace="other") == 1


def test_count_default_namespace(db):
    db.save_records(RECORDS[:3])
    # k01, k02, k03 -> 3
    assert db.count_records() == 3


def test_count_default_namespace_ignores_named_namespaces(db):
    db.save_records(RECORDS[:2])
    db.open(namespace="data")
    db.save_records(RECORDS, namespace="data")
    # default namespace holds only k01, k02 -> 2
    assert db.count_records() == 2


def test_count_after_delete(filled):
    filled.delete_records([b"k02", b"k04"], namespace="data")
    # 5 - 2 = 3
    assert filled.count_records(namespace="data") == 3
    # [k01, k04) now holds k01, k03 -> 2
    assert filled.count_records(b"k01", b"k04", namespace="data") == 2


def test_count_after_overwrite(filled):
    filled.save_records([(b"k03", b"new")], namespace="data")
    # same key replaced, 5 + 0 = 5
    assert filled.count_records(namespace="data") == 5


def test_count_with_compression(tmp_path):
    database = LMDBDatabase(
        storage_path=tmp_path,
        compression=True,
        map_size=16 * 1024 * 1024,
    )
    database.open(namespace="data")
    try:
        database.save_records(RECORDS, namespace="data")
        database.set_metadata(b"meta", namespace="data")
        # [k02, k05): k02, k03, k04 -> 3
        assert database.count_records(b"k02", b"k05", namespace="data") == 3
        # all records, metadata excluded -> 5
        assert database.count_records(namespace="data") == 5
    finally:
        database.close()
