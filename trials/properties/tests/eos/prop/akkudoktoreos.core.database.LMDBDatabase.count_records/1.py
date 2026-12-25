import numpy as np
import pytest

from akkudoktoreos.core.database import LMDBDatabase


@pytest.fixture(params=[False, True], ids=["plain", "compressed"])
def db(request, tmp_path):
    database = LMDBDatabase(
        storage_path=tmp_path,
        compression=request.param,
        compression_level=6,
        map_size=16 * 1024 * 1024,
    )
    database.open()
    yield database
    database.close()


KEYS = [b"b", b"d", b"f", b"h", b"j"]


def _fill(database, keys, namespace=None):
    database.open(namespace=namespace)
    database.save_records([(k, b"value-" + k) for k in keys], namespace=namespace)


def test_empty_default_namespace_counts_zero(db):
    assert db.count_records() == 0  # nothing saved


def test_empty_named_namespace_counts_zero(db):
    db.open(namespace="empty")
    assert db.count_records(namespace="empty") == 0  # nothing saved


def test_count_all_returns_int(db):
    _fill(db, KEYS)
    result = db.count_records()
    assert isinstance(result, int)
    assert result == 5  # b, d, f, h, j


@pytest.mark.parametrize(
    "start_key,end_key,expected",
    [
        (b"d", None, 4),  # d, f, h, j
        (b"c", None, 4),  # d, f, h, j
        (None, b"h", 3),  # b, d, f (h excluded)
        (None, b"g", 3),  # b, d, f
        (b"d", b"h", 2),  # d, f
        (b"c", b"i", 3),  # d, f, h
        (b"a", b"z", 5),  # b, d, f, h, j
        (b"b", b"j", 4),  # b, d, f, h (j excluded)
        (b"d", b"e", 1),  # d
        (b"d", b"d", 0),  # [d, d) is empty
        (b"e", b"f", 0),  # f excluded, nothing else
        (b"h", b"d", 0),  # reversed bounds give an empty interval
        (b"k", None, 0),  # all keys are below k
        (None, b"a", 0),  # all keys are above a
    ],
)
def test_count_half_open_range(db, start_key, end_key, expected):
    _fill(db, KEYS)
    assert db.count_records(start_key, end_key) == expected


def test_count_uses_bytewise_ordering_with_prefix_keys(db):
    _fill(db, [b"a", b"aa", b"ab", b"b", b"ba"])
    # [a, b) holds a, aa, ab = 3
    assert db.count_records(b"a", b"b") == 3
    # [aa, ba) holds aa, ab, b = 3
    assert db.count_records(b"aa", b"ba") == 3


@pytest.mark.parametrize("namespace", [None, "meta_ns"])
def test_metadata_is_not_counted(db, namespace):
    db.open(namespace=namespace)
    db.set_metadata(b"some-metadata", namespace=namespace)
    assert db.count_records(namespace=namespace) == 0  # metadata only, 0 records

    _fill(db, KEYS, namespace)
    assert db.count_records(namespace=namespace) == 5  # 5 records + metadata excluded
    # range covering every possible short key, metadata key included
    assert db.count_records(b"\x00", b"\xff" * 16, namespace=namespace) == 5
    assert db.count_records(None, b"d", namespace=namespace) == 1  # b
    assert db.count_records(b"d", None, namespace=namespace) == 4  # d, f, h, j


def test_namespaces_are_counted_separately(db):
    _fill(db, [b"a", b"b"], "first")
    _fill(db, [b"a", b"c", b"d"], "second")
    assert db.count_records(namespace="first") == 2  # a, b
    assert db.count_records(namespace="second") == 3  # a, c, d
    assert db.count_records(b"b", b"d", namespace="first") == 1  # b
    assert db.count_records(b"b", b"d", namespace="second") == 1  # c


def test_default_namespace_does_not_count_other_namespaces(db):
    _fill(db, [b"a", b"b"])
    _fill(db, [b"x", b"y", b"z"], "other")
    assert db.count_records() == 2  # only a, b are default-namespace records
    assert db.count_records(b"a", b"\xff") == 2  # same two records


def test_overwritten_key_is_counted_once(db):
    _fill(db, KEYS)
    db.save_records([(b"d", b"new-value")])
    assert db.count_records() == 5  # overwrite adds no record


def test_count_reflects_deletion(db):
    _fill(db, KEYS)
    db.delete_records([b"d", b"h"])
    assert db.count_records() == 3  # 5 - 2
    assert db.count_records(b"c", b"i") == 1  # f


def test_count_matches_numpy_reference_on_many_keys(db):
    rng = np.random.default_rng(1234)
    values = rng.choice(10_000, size=500, replace=False)
    # fixed-width big-endian keys sort the same way as the integers
    _fill(db, [int(v).to_bytes(4, "big") for v in values], "bulk")
    db.set_metadata(b"meta", namespace="bulk")

    assert db.count_records(namespace="bulk") == 500  # 500 unique keys

    for low, high in [(0, 10_000), (100, 200), (2_500, 7_500), (9_000, 9_001)]:
        # number of integers v with low <= v < high
        expected = int(np.sum((values >= low) & (values < high)))
        result = db.count_records(
            low.to_bytes(4, "big"), high.to_bytes(4, "big"), namespace="bulk"
        )
        assert result == expected
