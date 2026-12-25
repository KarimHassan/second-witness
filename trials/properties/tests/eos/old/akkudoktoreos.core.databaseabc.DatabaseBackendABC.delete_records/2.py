# Not executed. DatabaseBackendABC is abstract, so these tests run delete_records on the
# concrete subclasses that akkudoktoreos.core.database is assumed to provide.
# A stand-in subclass written here would only test itself.
# The real backends need storage, so each test uses a throwaway pytest tmp_path.
import importlib
import inspect

import pytest

from akkudoktoreos.core.databaseabc import DatabaseBackendABC

importlib.import_module("akkudoktoreos.core.database")


def _concrete_backends(cls):
    found = set()
    for sub in cls.__subclasses__():
        if not inspect.isabstract(sub) and sub.__module__.startswith("akkudoktoreos."):
            found.add(sub)
        found |= _concrete_backends(sub)
    return found


BACKENDS = sorted(_concrete_backends(DatabaseBackendABC), key=lambda c: c.__name__)

RECORDS = [(b"k1", b"v1"), (b"k2", b"v2"), (b"k3", b"v3")]


def _reset_singleton(cls):
    if hasattr(cls, "reset_instance"):
        cls.reset_instance()


@pytest.fixture(params=BACKENDS, ids=lambda c: c.__name__)
def make_db(request, tmp_path, monkeypatch):
    cls = request.param
    storage = tmp_path / "db"
    storage.mkdir()
    monkeypatch.setenv("EOS_DIR", str(tmp_path))
    monkeypatch.setenv("EOS_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(cls, "storage_path", property(lambda self: storage))
    opened = []

    def _make(namespace=None):
        _reset_singleton(cls)
        db = cls()
        db.open(namespace=namespace)
        opened.append(db)
        return db

    yield _make

    for db in opened:
        db.close()
    _reset_singleton(cls)


def _contents(db, namespace=None):
    return dict(db.iterate_records(namespace=namespace))


def test_concrete_backend_exists():
    assert BACKENDS, "no concrete DatabaseBackendABC subclass found to test"


def test_delete_single_record(make_db):
    db = make_db()
    db.save_records(RECORDS)
    assert db.delete_records([b"k2"]) == 1  # k2 exists: 1 deletion
    assert _contents(db) == {b"k1": b"v1", b"k3": b"v3"}
    assert db.count_records() == 2  # 3 saved - 1 deleted


def test_delete_all_records(make_db):
    db = make_db()
    db.save_records(RECORDS)
    assert db.delete_records([b"k1", b"k2", b"k3"]) == 3  # 1 + 1 + 1
    assert _contents(db) == {}
    assert db.count_records() == 0  # 3 - 3


def test_delete_missing_key_counts_zero(make_db):
    db = make_db()
    db.save_records(RECORDS)
    assert db.delete_records([b"absent"]) == 0  # nothing actually deleted
    assert _contents(db) == dict(RECORDS)


def test_delete_mixed_existing_and_missing(make_db):
    db = make_db()
    db.save_records(RECORDS)
    assert db.delete_records([b"k1", b"absent", b"k3"]) == 2  # 1 + 0 + 1
    assert _contents(db) == {b"k2": b"v2"}


def test_delete_duplicate_keys_counts_record_once(make_db):
    db = make_db()
    db.save_records(RECORDS)
    assert db.delete_records([b"k1", b"k1", b"k1"]) == 1  # only one record exists to delete
    assert _contents(db) == {b"k2": b"v2", b"k3": b"v3"}


def test_delete_twice_second_call_counts_zero(make_db):
    db = make_db()
    db.save_records(RECORDS)
    assert db.delete_records([b"k1"]) == 1  # present
    assert db.delete_records([b"k1"]) == 0  # already gone


def test_delete_accepts_generator(make_db):
    db = make_db()
    db.save_records(RECORDS)
    assert db.delete_records(k for k in (b"k1", b"k2")) == 2  # 1 + 1
    assert _contents(db) == {b"k3": b"v3"}


def test_delete_no_keys(make_db):
    db = make_db()
    db.save_records(RECORDS)
    assert db.delete_records([]) == 0  # no keys, no deletions
    assert _contents(db) == dict(RECORDS)


def test_delete_in_explicit_namespace_leaves_others(make_db):
    db = make_db()
    db.save_records(RECORDS, namespace="a")
    db.save_records(RECORDS, namespace="b")
    assert db.delete_records([b"k1"], namespace="a") == 1  # only namespace a
    assert _contents(db, "a") == {b"k2": b"v2", b"k3": b"v3"}
    assert _contents(db, "b") == dict(RECORDS)


def test_delete_without_namespace_uses_default(make_db):
    db = make_db(namespace="main")
    db.save_records(RECORDS)
    db.save_records(RECORDS, namespace="other")
    assert db.delete_records([b"k2"]) == 1  # one k2 in the default namespace
    assert _contents(db, "main") == {b"k1": b"v1", b"k3": b"v3"}
    assert _contents(db, "other") == dict(RECORDS)


def test_delete_key_only_in_other_namespace_counts_zero(make_db):
    db = make_db()
    db.save_records([(b"only_a", b"v")], namespace="a")
    db.save_records([(b"only_b", b"v")], namespace="b")
    assert db.delete_records([b"only_a"], namespace="b") == 0  # not present in b
    assert _contents(db, "a") == {b"only_a": b"v"}
    assert _contents(db, "b") == {b"only_b": b"v"}


def test_delete_preserves_metadata(make_db):
    db = make_db()
    db.set_metadata(b"meta")
    db.save_records(RECORDS)
    assert db.delete_records([b"k1", b"k2", b"k3"]) == 3  # metadata is not one of the keys
    assert db.get_metadata() == b"meta"
