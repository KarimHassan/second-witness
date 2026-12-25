import pytest

from akkudoktoreos.core.database import LMDBDatabase

NS = "count_test"
OTHER_NS = "count_other"

# Five keys in lexicographic order, deliberately with gaps between them.
KEYS = [b"b", b"d", b"f", b"h", b"j"]


@pytest.fixture
def db(tmp_path, monkeypatch):
    # Keep every file the library may create inside the temporary directory.
    monkeypatch.setenv("EOS_DIR", str(tmp_path))
    database = LMDBDatabase(storage_path=tmp_path, map_size=16 * 1024 * 1024)
    database.open(namespace=NS)
    database.open(namespace=OTHER_NS)
    # Guard: fail instead of counting (or altering) pre-existing data.
    assert list(database.iterate_records(namespace=NS)) == []
    assert list(database.iterate_records(namespace=OTHER_NS)) == []
    yield database
    database.close()


def _records(keys):
    return [(key, b"value-" + key) for key in keys]


@pytest.fixture
def filled(db):
    db.save_records(_records(KEYS), namespace=NS)
    return db


def test_empty_namespace_counts_zero(db):
    assert db.count_records(namespace=NS) == 0  # no records saved


def test_empty_namespace_with_bounds_counts_zero(db):
    assert db.count_records(b"a", b"z", namespace=NS) == 0  # no records saved


def test_unbounded_counts_all_records(filled):
    assert filled.count_records(namespace=NS) == 5  # b, d, f, h, j


def test_returns_int(filled):
    assert isinstance(filled.count_records(namespace=NS), int)


def test_start_key_is_inclusive(filled):
    assert filled.count_records(start_key=b"d", namespace=NS) == 4  # d, f, h, j


def test_end_key_is_exclusive(filled):
    assert filled.count_records(end_key=b"h", namespace=NS) == 3  # b, d, f


def test_both_bounds_half_open(filled):
    assert filled.count_records(b"d", b"h", namespace=NS) == 2  # d, f


def test_bounds_between_existing_keys(filled):
    assert filled.count_records(b"c", b"i", namespace=NS) == 3  # d, f, h


def test_start_key_between_existing_keys(filled):
    assert filled.count_records(start_key=b"e", namespace=NS) == 3  # f, h, j


def test_end_key_between_existing_keys(filled):
    assert filled.count_records(end_key=b"e", namespace=NS) == 2  # b, d


def test_bounds_wider_than_data(filled):
    assert filled.count_records(b"a", b"z", namespace=NS) == 5  # all five


def test_range_before_all_keys(filled):
    assert filled.count_records(end_key=b"a", namespace=NS) == 0  # nothing < a


def test_range_after_all_keys(filled):
    assert filled.count_records(start_key=b"k", namespace=NS) == 0  # nothing >= k


def test_range_inside_gap(filled):
    assert filled.count_records(b"e", b"ee", namespace=NS) == 0  # no key in [e, ee)


def test_equal_bounds_give_empty_interval(filled):
    assert filled.count_records(b"d", b"d", namespace=NS) == 0  # [d, d) is empty


def test_reversed_bounds_give_empty_interval(filled):
    assert filled.count_records(b"h", b"d", namespace=NS) == 0  # nothing >= h and < d


def test_adjacent_ranges_add_up(filled):
    left = filled.count_records(end_key=b"f", namespace=NS)
    right = filled.count_records(start_key=b"f", namespace=NS)
    assert left == 2  # b, d
    assert right == 3  # f, h, j
    assert left + right == 5  # 2 + 3


def test_multibyte_keys_use_byte_order(db):
    keys = [b"a", b"aa", b"ab", b"b"]
    db.save_records(_records(keys), namespace=NS)
    assert db.count_records(b"a", b"b", namespace=NS) == 3  # a, aa, ab
    assert db.count_records(b"aa", b"ab", namespace=NS) == 1  # aa


def test_overwriting_key_does_not_increase_count(filled):
    filled.save_records([(b"d", b"new-value")], namespace=NS)
    assert filled.count_records(namespace=NS) == 5  # 5 keys, one replaced


def test_count_reflects_deletion(filled):
    filled.delete_records([b"d", b"h"], namespace=NS)
    assert filled.count_records(namespace=NS) == 3  # 5 - 2
    assert filled.count_records(b"d", b"i", namespace=NS) == 1  # f


def test_metadata_only_counts_zero(db):
    db.set_metadata(b"meta", namespace=NS)
    assert db.count_records(namespace=NS) == 0  # metadata is not a record


def test_metadata_excluded_from_total(filled):
    filled.set_metadata(b"meta", namespace=NS)
    assert filled.count_records(namespace=NS) == 5  # 5 records + 0 for metadata


def test_metadata_excluded_from_wide_bounded_range(filled):
    filled.set_metadata(b"meta", namespace=NS)
    # The range spans practically the whole key space; only the 5 records count.
    assert filled.count_records(b"\x00", b"\xff" * 16, namespace=NS) == 5


def test_metadata_excluded_with_start_key_only(filled):
    filled.set_metadata(b"meta", namespace=NS)
    assert filled.count_records(start_key=b"\x00", namespace=NS) == 5  # 5 records


def test_metadata_excluded_with_end_key_only(filled):
    filled.set_metadata(b"meta", namespace=NS)
    assert filled.count_records(end_key=b"\xff" * 16, namespace=NS) == 5  # 5 records


def test_namespaces_are_counted_separately(filled):
    filled.save_records(_records([b"x", b"y"]), namespace=OTHER_NS)
    assert filled.count_records(namespace=NS) == 5  # b, d, f, h, j
    assert filled.count_records(namespace=OTHER_NS) == 2  # x, y


def test_default_namespace_is_separate_from_named(filled):
    before = filled.count_records()
    filled.save_records(_records([b"q"]))
    assert filled.count_records(b"q", b"r") == 1  # only q lies in [q, r)
    assert filled.count_records(namespace=NS) == 5  # named namespace unchanged
    assert filled.count_records() == before + 1  # one new default record
