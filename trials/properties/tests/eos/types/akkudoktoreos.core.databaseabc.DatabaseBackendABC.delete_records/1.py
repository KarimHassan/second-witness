# NOTE: delete_records is declared on an abstract base class. If it is abstract,
# this class has no deletion behaviour to verify, and every test below is SKIPPED.
# A skipped run is NOT evidence that delete_records is correct. In that case, run
# these contract checks against each concrete backend instead.
# No stand-in delete_records is written here, since that would only test the stand-in.

import pytest

from akkudoktoreos.core.databaseabc import DatabaseBackendABC


def _save_records(self, records, *, namespace=None):
    items = list(records)
    self.store.setdefault(namespace, {}).update(items)
    return len(items)


def _iterate_records(self, start_key=None, end_key=None, *, namespace=None, reverse=False):
    data = self.store.get(namespace, {})
    for key in sorted(data, reverse=reverse):
        if (start_key is None or key >= start_key) and (end_key is None or key < end_key):
            yield key, data[key]


def _count_records(self, start_key=None, end_key=None, *, namespace=None):
    return sum(1 for _ in _iterate_records(self, start_key, end_key, namespace=namespace))


def _get_key_range(self, *, namespace=None):
    data = self.store.get(namespace, {})
    return (min(data), max(data)) if data else (None, None)


def _unsupported(self, *args, **kwargs):
    raise NotImplementedError("not provided by the in-memory test storage")


@pytest.fixture
def db():
    abstract = DatabaseBackendABC.__abstractmethods__
    if "delete_records" in abstract:
        pytest.skip(
            "DatabaseBackendABC.delete_records is abstract: correctness is NOT verified"
        )

    storage = {
        "save_records": _save_records,
        "iterate_records": _iterate_records,
        "count_records": _count_records,
        "get_key_range": _get_key_range,
    }
    # Fill only the abstract methods; delete_records stays inherited.
    methods = {name: storage.get(name, _unsupported) for name in abstract}
    backend_class = type("InMemoryBackend", (DatabaseBackendABC,), methods)

    backend = backend_class()
    backend.store = {
        None: {b"a": b"1", b"b": b"2", b"c": b"3"},
        "other": {b"a": b"10", b"z": b"26"},
    }
    return backend


def test_deletes_existing_keys_and_returns_count(db):
    # 2 existing keys requested -> 2 deleted
    assert db.delete_records([b"a", b"c"]) == 2
    # 3 records - 2 deleted = only b"b" remains
    assert db.store[None] == {b"b": b"2"}


def test_missing_keys_are_not_counted(db):
    # 0 of the 2 requested keys exist -> 0
    assert db.delete_records([b"x", b"y"]) == 0
    # 3 records - 0 = 3
    assert len(db.store[None]) == 3


def test_mixed_existing_and_missing_keys(db):
    # requested b"a", b"x", b"b": 3 keys - 1 missing = 2
    assert db.delete_records([b"a", b"x", b"b"]) == 2
    assert db.store[None] == {b"c": b"3"}


def test_duplicate_key_is_deleted_only_once(db):
    # b"a" can actually be deleted once, so the two requests count as 1
    assert db.delete_records([b"a", b"a"]) == 1
    assert db.store[None] == {b"b": b"2", b"c": b"3"}


def test_accepts_one_shot_iterable(db):
    keys = (key for key in (b"a", b"b"))
    # the generator yields 2 existing keys -> 2
    assert db.delete_records(keys) == 2
    assert db.store[None] == {b"c": b"3"}


def test_empty_iterable_deletes_nothing(db):
    # no keys requested -> 0
    assert db.delete_records([]) == 0
    assert len(db.store[None]) == 3


def test_second_deletion_returns_zero(db):
    # first call: 1 existing key -> 1
    assert db.delete_records([b"a"]) == 1
    # second call: the key is already gone -> 0
    assert db.delete_records([b"a"]) == 0


def test_namespace_is_respected(db):
    # b"a" and b"z" both exist in "other" -> 2
    assert db.delete_records([b"a", b"z"], namespace="other") == 2
    assert db.store["other"] == {}
    # the root namespace keeps all 3 records, including its own b"a"
    assert db.store[None] == {b"a": b"1", b"b": b"2", b"c": b"3"}


# NOT SETTLED: After open(namespace="x"), does delete_records(namespace=None) act on "x" or on the root namespace ("default/root" allows both readings)?
