import uuid

import pytest

from akkudoktoreos.core.database import SQLiteDatabase


@pytest.fixture
def db(tmp_path, monkeypatch):
    # Keep any configuration or data the library creates inside the temporary directory.
    monkeypatch.setenv("EOS_DIR", str(tmp_path))
    monkeypatch.setenv("EOS_CONFIG_DIR", str(tmp_path))
    database = SQLiteDatabase()
    path = tmp_path / f"{uuid.uuid4().hex}.db"
    database.db_file = path
    database.open()
    # Guard against writing test records into a real database.
    assert database.db_file == path
    yield database
    database.close()


@pytest.fixture
def ns():
    return f"ns_{uuid.uuid4().hex}"


KEYS = [b"b", b"d", b"f", b"h", b"j"]


def _fill(database, namespace, keys=KEYS):
    database.save_records([(k, b"value-" + k) for k in keys], namespace=namespace)


def test_empty_namespace_counts_zero(db, ns):
    # No records saved: 0
    assert db.count_records(namespace=ns) == 0


def test_empty_namespace_with_bounds_counts_zero(db, ns):
    # No records saved, so any range holds 0
    assert db.count_records(b"a", b"z", namespace=ns) == 0


def test_unbounded_counts_all_records(db, ns):
    _fill(db, ns)
    # b, d, f, h, j = 5
    assert db.count_records(namespace=ns) == 5


def test_return_type_is_int(db, ns):
    _fill(db, ns)
    assert isinstance(db.count_records(namespace=ns), int)


def test_start_key_is_inclusive(db, ns):
    _fill(db, ns)
    # keys >= d: d, f, h, j = 4
    assert db.count_records(start_key=b"d", namespace=ns) == 4


def test_end_key_is_exclusive(db, ns):
    _fill(db, ns)
    # keys < h: b, d, f = 3
    assert db.count_records(end_key=b"h", namespace=ns) == 3


def test_half_open_range(db, ns):
    _fill(db, ns)
    # d <= key < h: d, f = 2
    assert db.count_records(b"d", b"h", namespace=ns) == 2


def test_bounds_between_stored_keys(db, ns):
    _fill(db, ns)
    # c <= key < i: d, f, h = 3
    assert db.count_records(b"c", b"i", namespace=ns) == 3


def test_range_covering_all_keys(db, ns):
    _fill(db, ns)
    # a <= key < z: all 5
    assert db.count_records(b"a", b"z", namespace=ns) == 5


def test_range_below_all_keys(db, ns):
    _fill(db, ns)
    # key < b: none = 0
    assert db.count_records(end_key=b"b", namespace=ns) == 0


def test_range_above_all_keys(db, ns):
    _fill(db, ns)
    # key >= k: none = 0
    assert db.count_records(start_key=b"k", namespace=ns) == 0


def test_equal_bounds_form_empty_range(db, ns):
    _fill(db, ns)
    # [f, f) contains nothing = 0
    assert db.count_records(b"f", b"f", namespace=ns) == 0


def test_reversed_bounds_form_empty_range(db, ns):
    _fill(db, ns)
    # no key satisfies h <= key < d = 0
    assert db.count_records(b"h", b"d", namespace=ns) == 0


def test_adjacent_ranges_partition_records(db, ns):
    _fill(db, ns)
    # key < f: b, d = 2
    assert db.count_records(end_key=b"f", namespace=ns) == 2
    # key >= f: f, h, j = 3; 2 + 3 = 5
    assert db.count_records(start_key=b"f", namespace=ns) == 3


def test_insertion_order_does_not_matter(db, ns):
    _fill(db, ns, [b"j", b"b", b"h", b"d", b"f"])
    # d <= key < j: d, f, h = 3
    assert db.count_records(b"d", b"j", namespace=ns) == 3


def test_binary_keys_compare_bytewise(db, ns):
    _fill(db, ns, [b"\x00", b"\x01", b"\x7f", b"\x80", b"\xff"])
    # 0x01 <= key < 0x80: 0x01, 0x7f = 2
    assert db.count_records(b"\x01", b"\x80", namespace=ns) == 2
    # key >= 0x80: 0x80, 0xff = 2
    assert db.count_records(start_key=b"\x80", namespace=ns) == 2


def test_prefix_keys_sort_before_longer_keys(db, ns):
    _fill(db, ns, [b"a", b"aa", b"ab", b"b"])
    # aa <= key < b: aa, ab = 2
    assert db.count_records(b"aa", b"b", namespace=ns) == 2


def test_metadata_is_excluded(db, ns):
    _fill(db, ns)
    db.set_metadata(b"meta", namespace=ns)
    # 5 records; metadata adds 0
    assert db.count_records(namespace=ns) == 5


def test_metadata_only_counts_zero(db, ns):
    db.set_metadata(b"meta", namespace=ns)
    # 0 records; metadata adds 0
    assert db.count_records(namespace=ns) == 0


def test_namespaces_are_counted_separately(db, ns):
    other = ns + "_other"
    _fill(db, ns)
    _fill(db, other, [b"b", b"x"])
    # first namespace: 5
    assert db.count_records(namespace=ns) == 5
    # second namespace: b, x = 2
    assert db.count_records(namespace=other) == 2


def test_default_namespace_set_by_open(db, ns):
    other = ns + "_other"
    db.close()
    db.open(namespace=ns)
    _fill(db, ns)
    _fill(db, other, [b"x", b"y"])
    # the default namespace holds 5 records; the other 2 do not count
    assert db.count_records() == 5


def test_replacing_a_key_does_not_increase_count(db, ns):
    _fill(db, ns)
    db.save_records([(b"d", b"new")], namespace=ns)
    # d already exists: 5 + 0 = 5
    assert db.count_records(namespace=ns) == 5


def test_deleted_records_are_not_counted(db, ns):
    _fill(db, ns)
    db.delete_records([b"d", b"h"], namespace=ns)
    # 5 - 2 = 3
    assert db.count_records(namespace=ns) == 3
    # d <= key < h: only f = 1
    assert db.count_records(b"d", b"h", namespace=ns) == 1


def test_many_records(db, ns):
    _fill(db, ns, [f"{i:04d}".encode() for i in range(1000)])
    # indices 100..899: 900 - 100 = 800
    assert db.count_records(b"0100", b"0900", namespace=ns) == 800

# NOT SETTLED: namespace=None when open() set no default, with records also stored under named namespaces | Should count_records() count only the un-namespaced records, or the records of all namespaces?
