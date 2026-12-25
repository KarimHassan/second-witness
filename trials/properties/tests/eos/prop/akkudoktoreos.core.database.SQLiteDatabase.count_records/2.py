import pytest

from akkudoktoreos.core.database import SQLiteDatabase

# Keys listed in ascending lexicographic (unsigned byte) order.
KEYS = [b"a", b"b", b"c", b"d", b"e"]


@pytest.fixture
def db(tmp_path, monkeypatch):
    # Keep any configuration or database files inside a throwaway directory.
    monkeypatch.setenv("EOS_DIR", str(tmp_path))
    database = SQLiteDatabase()
    database.db_file = tmp_path / "count_records.sqlite"
    database.open()
    yield database
    database.close()


def fill(database, keys, namespace=None):
    database.save_records([(key, b"value") for key in keys], namespace=namespace)


def test_empty_database_counts_zero(db):
    assert db.count_records() == 0  # no records saved


def test_counts_all_records_without_bounds(db):
    fill(db, KEYS)
    result = db.count_records()
    assert isinstance(result, int)
    assert result == 5  # a, b, c, d, e


@pytest.mark.parametrize(
    "start_key, end_key, expected",
    [
        (b"b", b"d", 2),  # b, c (d excluded)
        (b"a", b"e", 4),  # a, b, c, d (e excluded)
        (b"c", None, 3),  # c, d, e (start included)
        (None, b"c", 2),  # a, b (end excluded)
        (b"c", b"d", 1),  # c
        (b"c", b"c", 0),  # [c, c) is empty
        (b"d", b"b", 0),  # reversed bounds contain no key
        (b"bb", b"dd", 2),  # c, d (bounds need not exist)
        (b"0", b"z", 5),  # all five lie inside
        (b"f", None, 0),  # all keys are below f
        (None, b"a", 0),  # no key is below a
    ],
)
def test_half_open_range(db, start_key, end_key, expected):
    fill(db, KEYS)
    assert db.count_records(start_key, end_key) == expected


def test_insertion_order_does_not_matter(db):
    fill(db, [b"d", b"a", b"e", b"c", b"b"])
    assert db.count_records(b"b", b"e") == 3  # b, c, d


def test_adjacent_ranges_add_up_to_total(db):
    fill(db, KEYS)
    left = db.count_records(None, b"c")  # a, b = 2
    right = db.count_records(b"c", None)  # c, d, e = 3
    assert left == 2
    assert right == 3
    assert left + right == db.count_records()  # 2 + 3 = 5


def test_bytes_are_ordered_lexicographically_not_numerically(db):
    fill(db, [b"1", b"10", b"2", b"9"])
    # order: 1 < 10 < 2 < 9, so [1, 2) holds 1 and 10
    assert db.count_records(b"1", b"2") == 2


def test_prefix_sorts_before_longer_key(db):
    fill(db, [b"a", b"a\x00", b"aa", b"b"])
    # [a\x00, b) holds a\x00 and aa
    assert db.count_records(b"a\x00", b"b") == 2


def test_high_and_zero_bytes_are_unsigned(db):
    fill(db, [b"\x00", b"\x7f", b"\x80", b"\xff"])
    assert db.count_records(b"\x80", None) == 2  # 80, ff
    assert db.count_records(None, b"\x80") == 2  # 00, 7f


def test_replacing_a_record_does_not_increase_count(db):
    fill(db, [b"a", b"b"])
    db.save_records([(b"a", b"new value")])
    assert db.count_records() == 2  # a replaced, b unchanged


def test_deleted_records_are_not_counted(db):
    fill(db, KEYS)
    db.delete_records([b"b", b"d"])
    assert db.count_records() == 3  # 5 - 2
    assert db.count_records(b"a", b"d") == 2  # a, c


def test_metadata_alone_is_not_counted(db):
    db.set_metadata(b"meta")
    assert db.count_records() == 0  # metadata is excluded


def test_metadata_is_not_counted_with_records(db):
    fill(db, KEYS)
    db.set_metadata(b"meta")
    assert db.count_records() == 5  # 5 records + 0 for metadata


def test_namespaces_are_counted_separately(db):
    fill(db, [b"a", b"b", b"c"], namespace="first")
    fill(db, [b"a", b"d"], namespace="second")
    db.set_metadata(b"meta", namespace="second")
    assert db.count_records(namespace="first") == 3  # a, b, c
    assert db.count_records(namespace="second") == 2  # a, d
    assert db.count_records(b"b", b"d", namespace="first") == 2  # b, c
    assert db.count_records(b"b", b"d", namespace="second") == 0  # d excluded


def test_unused_namespace_counts_zero(db):
    fill(db, KEYS, namespace="used")
    assert db.count_records(namespace="unused") == 0  # nothing saved there


def test_default_namespace_set_by_open_is_used(db):
    db.close()
    db.open(namespace="chosen")
    fill(db, [b"a", b"b"])
    fill(db, [b"c"], namespace="other")
    assert db.count_records() == 2  # a, b in the default namespace
    assert db.count_records(namespace="chosen") == 2  # same namespace
    assert db.count_records(namespace="other") == 1  # c
