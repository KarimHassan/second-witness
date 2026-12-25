import inspect

import pytest

import akkudoktoreos.core.database  # noqa: F401  (registers the concrete backends)
from akkudoktoreos.core.databaseabc import DatabaseBackendABC

# delete_records has its contract on the abstract base class, which cannot store
# anything itself. The contract is therefore checked on every concrete backend
# that the library provides. These backends persist to disk, so each one is
# redirected to a throwaway pytest temporary directory.


def _concrete_backends(cls):
    found = []
    for sub in cls.__subclasses__():
        if not inspect.isabstract(sub) and sub.__module__.startswith("akkudoktoreos."):
            found.append(sub)
        found.extend(_concrete_backends(sub))
    return list(dict.fromkeys(found))


BACKENDS = _concrete_backends(DatabaseBackendABC)

RECORDS = [(b"k1", b"v1"), (b"k2", b"v2"), (b"k3", b"v3")]


@pytest.fixture(params=BACKENDS, ids=lambda cls: cls.__name__)
def make_db(request, tmp_path):
    opened = []

    def _make(namespace=None):
        # A new subclass per call gives a new singleton instance for each test.
        isolated = type(
            f"Isolated{request.param.__name__}",
            (request.param,),
            {"storage_path": property(lambda self: tmp_path)},
        )
        db = isolated()
        db.open(namespace=namespace)
        opened.append(db)
        return db

    yield _make

    for db in opened:
        db.close()


def _contents(db, namespace=None):
    return dict(db.iterate_records(namespace=namespace))


def test_concrete_backends_are_available():
    assert BACKENDS


def test_delete_single_existing_record(make_db):
    db = make_db()
    db.save_records(RECORDS)

    deleted = db.delete_records([b"k2"])

    assert deleted == 1  # one requested key, and it exists
    assert _contents(db) == {b"k1": b"v1", b"k3": b"v3"}
    assert db.count_records() == 2  # 3 saved - 1 deleted


def test_delete_multiple_existing_records(make_db):
    db = make_db()
    db.save_records(RECORDS)

    deleted = db.delete_records([b"k1", b"k3"])

    assert deleted == 2  # k1 + k3
    assert _contents(db) == {b"k2": b"v2"}


def test_delete_all_records(make_db):
    db = make_db()
    db.save_records(RECORDS)

    deleted = db.delete_records([b"k1", b"k2", b"k3"])

    assert deleted == 3  # all 3 saved records
    assert _contents(db) == {}
    assert db.count_records() == 0  # 3 - 3


def test_delete_missing_key_is_not_counted(make_db):
    db = make_db()
    db.save_records(RECORDS)

    deleted = db.delete_records([b"missing"])

    assert deleted == 0  # nothing was actually deleted
    assert _contents(db) == dict(RECORDS)


def test_delete_mix_of_existing_and_missing_keys(make_db):
    db = make_db()
    db.save_records(RECORDS)

    deleted = db.delete_records([b"k1", b"missing1", b"k3", b"missing2"])

    assert deleted == 2  # 4 requested - 2 missing
    assert _contents(db) == {b"k2": b"v2"}


def test_delete_duplicate_key_is_counted_once(make_db):
    db = make_db()
    db.save_records(RECORDS)

    deleted = db.delete_records([b"k1", b"k1", b"k1"])

    assert deleted == 1  # only one record can actually be removed
    assert _contents(db) == {b"k2": b"v2", b"k3": b"v3"}


def test_delete_same_key_twice_in_separate_calls(make_db):
    db = make_db()
    db.save_records(RECORDS)

    assert db.delete_records([b"k1"]) == 1  # record exists
    assert db.delete_records([b"k1"]) == 0  # already gone
    assert db.count_records() == 2  # 3 - 1


def test_delete_accepts_one_shot_iterable(make_db):
    db = make_db()
    db.save_records(RECORDS)

    deleted = db.delete_records(key for key in (b"k1", b"k2"))

    assert deleted == 2  # k1 + k2
    assert _contents(db) == {b"k3": b"v3"}


def test_delete_empty_iterable(make_db):
    db = make_db()
    db.save_records(RECORDS)

    deleted = db.delete_records([])

    assert deleted == 0  # no keys given
    assert _contents(db) == dict(RECORDS)


def test_delete_matches_whole_key_only(make_db):
    db = make_db()
    db.save_records([(b"a", b"1"), (b"ab", b"2"), (b"abc", b"3")])

    deleted = db.delete_records([b"ab"])

    assert deleted == 1  # only the exact key b"ab"
    assert _contents(db) == {b"a": b"1", b"abc": b"3"}


def test_delete_binary_keys(make_db):
    db = make_db()
    db.save_records([(b"\x00\x01", b"1"), (b"\x00\x02", b"2"), (b"\xff\x00", b"3")])

    deleted = db.delete_records([b"\x00\x01", b"\xff\x00"])

    assert deleted == 2  # two exact binary keys
    assert _contents(db) == {b"\x00\x02": b"2"}


def test_delete_only_affects_given_namespace(make_db):
    db = make_db()
    db.save_records(RECORDS, namespace="alpha")
    db.save_records(RECORDS, namespace="beta")

    deleted = db.delete_records([b"k1", b"k2"], namespace="alpha")

    assert deleted == 2  # k1 + k2 in alpha only
    assert _contents(db, "alpha") == {b"k3": b"v3"}
    assert _contents(db, "beta") == dict(RECORDS)


def test_delete_key_present_only_in_other_namespace(make_db):
    db = make_db()
    db.save_records([(b"only_alpha", b"1")], namespace="alpha")
    db.save_records([(b"only_beta", b"2")], namespace="beta")

    deleted = db.delete_records([b"only_alpha"], namespace="beta")

    assert deleted == 0  # the key does not exist in beta
    assert _contents(db, "alpha") == {b"only_alpha": b"1"}
    assert _contents(db, "beta") == {b"only_beta": b"2"}


def test_delete_without_namespace_uses_default_namespace(make_db):
    db = make_db(namespace="alpha")
    db.save_records(RECORDS, namespace="alpha")
    db.save_records(RECORDS, namespace="beta")

    deleted = db.delete_records([b"k1"])

    assert deleted == 1  # k1 in the default namespace, alpha
    assert _contents(db, "alpha") == {b"k2": b"v2", b"k3": b"v3"}
    assert _contents(db, "beta") == dict(RECORDS)


def test_delete_many_records(make_db):
    db = make_db()
    keys = [f"{i:05d}".encode() for i in range(2000)]
    db.save_records((key, b"v") for key in keys)

    deleted = db.delete_records(keys[::2])

    assert deleted == 1000  # indices 0, 2, ..., 1998 = 2000 / 2
    assert db.count_records() == 1000  # 2000 - 1000
    assert list(_contents(db)) == keys[1::2]
