import numpy as np
import pytest

from akkudoktoreos.core.database import LMDBDatabase

KEYS = [b"b", b"d", b"f", b"h", b"j"]


def make_db(path, compression=False):
    db = LMDBDatabase(
        storage_path=path,
        compression=compression,
        compression_level=6,
        map_size=16 * 1024 * 1024,
    )
    db.open()
    return db


@pytest.fixture
def db(tmp_path):
    database = make_db(tmp_path)
    yield database
    database.close()


def fill(db, keys=KEYS, namespace=None):
    db.save_records([(key, b"value-" + key) for key in keys], namespace=namespace)


@pytest.mark.parametrize("namespace", [None, "measurements"])
def test_empty_namespace_counts_zero(db, namespace):
    # no records saved -> 0
    assert db.count_records(namespace=namespace) == 0


@pytest.mark.parametrize("namespace", [None, "measurements"])
def test_no_bounds_counts_all_records(db, namespace):
    fill(db, namespace=namespace)
    # b, d, f, h, j -> 5
    assert db.count_records(namespace=namespace) == 5


@pytest.mark.parametrize(
    "start_key, end_key, expected",
    [
        (b"d", None, 4),  # d, f, h, j (start included)
        (b"e", None, 3),  # f, h, j
        (None, b"h", 3),  # b, d, f (end excluded)
        (None, b"i", 4),  # b, d, f, h
        (b"d", b"h", 2),  # d, f
        (b"c", b"i", 3),  # d, f, h
        (b"f", b"g", 1),  # f
        (b"f", b"f", 0),  # [f, f) is empty
        (b"e", b"f", 0),  # nothing from e up to but excluding f
        (b"a", b"z", 5),  # b, d, f, h, j
        (b"k", None, 0),  # nothing at or after k
        (None, b"b", 0),  # nothing before b
        (None, b"a", 0),  # nothing before a
    ],
)
@pytest.mark.parametrize("namespace", [None, "measurements"])
def test_half_open_range(db, namespace, start_key, end_key, expected):
    fill(db, namespace=namespace)
    assert db.count_records(start_key, end_key, namespace=namespace) == expected


def test_keys_sharing_a_prefix(db):
    fill(db, keys=[b"a", b"aa", b"ab", b"b"])
    # byte order: a < aa < ab < b; [a, ab) -> a, aa = 2
    assert db.count_records(b"a", b"ab") == 2
    # [aa, b) -> aa, ab = 2
    assert db.count_records(b"aa", b"b") == 2


@pytest.mark.parametrize("namespace", [None, "measurements"])
def test_metadata_only_counts_zero(db, namespace):
    db.set_metadata(b"meta", namespace=namespace)
    # 0 records + metadata (excluded) -> 0
    assert db.count_records(namespace=namespace) == 0


@pytest.mark.parametrize("namespace", [None, "measurements"])
def test_metadata_is_excluded_from_total(db, namespace):
    fill(db, namespace=namespace)
    db.set_metadata(b"meta", namespace=namespace)
    # 5 records + metadata (excluded) -> 5
    assert db.count_records(namespace=namespace) == 5


@pytest.mark.parametrize("namespace", [None, "measurements"])
def test_metadata_is_excluded_from_wide_range(db, namespace):
    fill(db, namespace=namespace)
    db.set_metadata(b"meta", namespace=namespace)
    # range spans practically every key; 5 records, metadata excluded -> 5
    assert db.count_records(b"\x00", b"\xff" * 16, namespace=namespace) == 5


def test_named_namespaces_are_counted_separately(db):
    fill(db, keys=[b"a", b"b", b"c"], namespace="first")
    fill(db, keys=[b"a", b"d"], namespace="second")
    # first: a, b, c -> 3
    assert db.count_records(namespace="first") == 3
    # second: a, d -> 2
    assert db.count_records(namespace="second") == 2
    # first in [b, z): b, c -> 2
    assert db.count_records(b"b", b"z", namespace="first") == 2
    # second in [b, z): d -> 1
    assert db.count_records(b"b", b"z", namespace="second") == 1


def test_default_namespace_excludes_named_namespace_content(db):
    fill(db, keys=[b"a", b"b"])
    fill(db, keys=[b"c", b"d", b"e"], namespace="measurements")
    # default holds only a, b -> 2
    assert db.count_records() == 2
    # named holds c, d, e -> 3
    assert db.count_records(namespace="measurements") == 3


def test_overwritten_key_is_counted_once(db):
    fill(db)
    db.save_records([(b"d", b"new value")])
    # still b, d, f, h, j -> 5
    assert db.count_records() == 5


def test_deleted_records_are_not_counted(db):
    fill(db)
    db.delete_records([b"d", b"h"])
    # 5 - 2 = 3 (b, f, j)
    assert db.count_records() == 3
    # [c, i) -> f = 1
    assert db.count_records(b"c", b"i") == 1


def test_compression_does_not_change_count(tmp_path):
    database = make_db(tmp_path, compression=True)
    try:
        fill(database)
        # b, d, f, h, j -> 5
        assert database.count_records() == 5
        # [d, j) -> d, f, h = 3
        assert database.count_records(b"d", b"j") == 3
    finally:
        database.close()


def test_many_integer_keys_with_random_bounds(db):
    rng = np.random.default_rng(1234)
    numbers = rng.choice(100_000, size=500, replace=False)
    # fixed-width big-endian keys sort in the same order as the integers
    db.save_records([(int(n).to_bytes(4, "big"), b"x") for n in numbers])

    # 500 distinct keys -> 500
    assert db.count_records() == 500

    for _ in range(25):
        low, high = sorted(int(v) for v in rng.integers(0, 100_000, size=2))
        # number of integers n with low <= n < high
        expected = int(np.sum((numbers >= low) & (numbers < high)))
        assert db.count_records(low.to_bytes(4, "big"), high.to_bytes(4, "big")) == expected
