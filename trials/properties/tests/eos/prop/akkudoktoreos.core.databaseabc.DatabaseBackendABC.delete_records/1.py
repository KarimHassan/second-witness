# NOTE: the outline has no single-record delete primitive, so delete_records is probably
# abstract in DatabaseBackendABC. The stub below deliberately does not override it, so
# that these tests never check a delete implementation written by the tests themselves.
# If it is abstract, building the stub raises TypeError and every test fails. That result
# says nothing about correctness: the tests must then be pointed at a concrete backend.

import pytest

from akkudoktoreos.core.databaseabc import DatabaseBackendABC


def make_backend():
    """Build an in-memory backend that inherits delete_records from the class under test."""

    def provider_id(self):
        return "memory"

    def open(self, *, namespace=None):
        self.default_namespace = namespace
        self._is_open = True

    def close(self):
        self._is_open = False

    def flush(self, *, namespace=None):
        pass

    def _space(self, namespace):
        name = self.default_namespace if namespace is None else namespace
        return self.store.setdefault(name, {})

    def set_metadata(self, metadata, *, namespace=None):
        name = self.default_namespace if namespace is None else namespace
        self.meta[name] = metadata

    def get_metadata(self, *, namespace=None):
        name = self.default_namespace if namespace is None else namespace
        return self.meta.get(name)

    def save_records(self, records, *, namespace=None):
        items = list(records)
        self._space(namespace).update(items)
        return len(items)

    def iterate_records(self, start_key=None, end_key=None, *, namespace=None, reverse=False):
        for key, value in sorted(self._space(namespace).items(), reverse=reverse):
            if (start_key is None or key >= start_key) and (end_key is None or key < end_key):
                yield key, value

    def count_records(self, start_key=None, end_key=None, *, namespace=None):
        return sum(1 for _ in self.iterate_records(start_key, end_key, namespace=namespace))

    def get_key_range(self, *, namespace=None):
        keys = sorted(self._space(namespace))
        return (keys[0], keys[-1]) if keys else (None, None)

    def get_backend_stats(self, *, namespace=None):
        return {}

    methods = {
        f.__name__: f
        for f in (
            provider_id, open, close, flush, _space, set_metadata, get_metadata,
            save_records, iterate_records, count_records, get_key_range, get_backend_stats,
        )
    }
    # A new class on every call keeps SingletonMixin from sharing state between tests.
    cls = type("MemoryBackend", (DatabaseBackendABC,), methods)
    backend = cls()
    backend.store = {}
    backend.meta = {}
    backend.default_namespace = None
    backend._is_open = True
    return backend


RECORDS = [(b"a", b"1"), (b"b", b"2"), (b"c", b"3")]


def contents(backend, namespace=None):
    return dict(backend.iterate_records(namespace=namespace))


@pytest.fixture
def backend():
    db = make_backend()
    db.save_records(RECORDS)
    return db


def test_delete_single_existing_key(backend):
    # 1 requested key exists -> 1 deleted
    assert backend.delete_records([b"b"]) == 1
    # {a, b, c} - {b} = {a, c}
    assert contents(backend) == {b"a": b"1", b"c": b"3"}


def test_delete_all_keys(backend):
    # 3 requested keys, all exist -> 3 deleted
    assert backend.delete_records([b"a", b"b", b"c"]) == 3
    # 3 - 3 = 0 records remain
    assert contents(backend) == {}


def test_delete_missing_key_returns_zero(backend):
    # 0 of 1 requested keys exist -> 0 deleted
    assert backend.delete_records([b"z"]) == 0
    assert contents(backend) == dict(RECORDS)


def test_delete_counts_only_existing_keys(backend):
    # a and c exist, y and z do not -> 2 deleted
    assert backend.delete_records([b"a", b"y", b"c", b"z"]) == 2
    # {a, b, c} - {a, c} = {b}
    assert contents(backend) == {b"b": b"2"}


def test_delete_duplicate_key_counted_once(backend):
    # "a" is listed twice but only 1 record can actually be deleted
    assert backend.delete_records([b"a", b"a"]) == 1
    assert contents(backend) == {b"b": b"2", b"c": b"3"}


def test_delete_twice_second_call_returns_zero(backend):
    # first call removes 1 record
    assert backend.delete_records([b"a"]) == 1
    # it is already gone -> 0
    assert backend.delete_records([b"a"]) == 0


def test_delete_accepts_generator(backend):
    keys = (key for key in (b"a", b"b"))
    # 2 existing keys yielded -> 2 deleted
    assert backend.delete_records(keys) == 2
    assert contents(backend) == {b"c": b"3"}


def test_delete_empty_iterable(backend):
    # no keys requested -> 0 deleted
    assert backend.delete_records([]) == 0
    assert contents(backend) == dict(RECORDS)


def test_delete_in_named_namespace_leaves_others(backend):
    backend.save_records(RECORDS, namespace="other")
    # "a" exists once in "other" -> 1 deleted
    assert backend.delete_records([b"a"], namespace="other") == 1
    assert contents(backend, "other") == {b"b": b"2", b"c": b"3"}
    assert contents(backend) == dict(RECORDS)


def test_delete_key_present_only_in_other_namespace(backend):
    backend.save_records([(b"x", b"9")], namespace="other")
    # "x" is not in the root namespace -> 0 deleted there
    assert backend.delete_records([b"x"]) == 0
    assert contents(backend, "other") == {b"x": b"9"}


# NOT SETTLED: after open(namespace="x"), does namespace=None in delete_records mean "x" (the default) or the root namespace, since the class documentation says "default/root"?
