import pytest

from akkudoktoreos.core.databaseabc import DatabaseBackendABC

# Scope: these tests exercise the delete_records defined by DatabaseBackendABC itself.
# The subclass below supplies in-memory storage for the other methods and deliberately
# does NOT override delete_records, so the tests never check a test-written deletion.
# If delete_records is abstract, every test fails at setup. That means there is no
# implementation in this class to verify (the concrete backends need their own tests),
# not that a deletion gave a wrong result.


def _make_backend():
    """Return a fresh in-memory backend (a new class each time, as the base is a singleton)."""

    class MemoryBackend(DatabaseBackendABC):
        def __init__(self):
            super().__init__()
            self.store = {}
            self.metadata = {}
            self.default_namespace = None
            self._is_open = True

        @property
        def is_open(self):
            return self._is_open

        def provider_id(self):
            return "memory-test"

        def open(self, *, namespace=None):
            self._is_open = True
            self.default_namespace = namespace

        def close(self):
            self._is_open = False

        def flush(self, *, namespace=None):
            pass

        def set_metadata(self, metadata, *, namespace=None):
            self.metadata[namespace] = metadata

        def get_metadata(self, *, namespace=None):
            return self.metadata.get(namespace)

        def save_records(self, records, *, namespace=None):
            items = list(records)
            self.store.setdefault(namespace, {}).update(items)
            return len(items)

        def iterate_records(self, start_key=None, end_key=None, *, namespace=None, reverse=False):
            data = self.store.get(namespace, {})
            for key in sorted(data, reverse=reverse):
                if (start_key is None or key >= start_key) and (end_key is None or key < end_key):
                    yield key, data[key]

        def count_records(self, start_key=None, end_key=None, *, namespace=None):
            return sum(1 for _ in self.iterate_records(start_key, end_key, namespace=namespace))

        def get_key_range(self, *, namespace=None):
            keys = sorted(self.store.get(namespace, {}))
            return (keys[0], keys[-1]) if keys else (None, None)

        def get_backend_stats(self, *, namespace=None):
            return {}

    abstract = getattr(DatabaseBackendABC, "__abstractmethods__", frozenset())
    if "delete_records" in abstract:
        pytest.fail(
            "delete_records is abstract in DatabaseBackendABC: no implementation to verify here"
        )
    return MemoryBackend()


def _filled_backend(namespace=None):
    backend = _make_backend()
    backend.save_records([(b"a", b"1"), (b"b", b"2"), (b"c", b"3")], namespace=namespace)
    return backend


def _keys(backend, namespace=None):
    return [key for key, _ in backend.iterate_records(namespace=namespace)]


def test_delete_single_existing_key():
    backend = _filled_backend()
    assert backend.delete_records([b"b"]) == 1  # {b} exists: 1 deleted
    assert _keys(backend) == [b"a", b"c"]  # {a,b,c} - {b}


def test_delete_multiple_existing_keys():
    backend = _filled_backend()
    assert backend.delete_records([b"a", b"c"]) == 2  # a + c = 2
    assert _keys(backend) == [b"b"]  # {a,b,c} - {a,c}


def test_delete_all_keys():
    backend = _filled_backend()
    assert backend.delete_records([b"a", b"b", b"c"]) == 3  # 3 stored, 3 named
    assert backend.count_records() == 0  # 3 - 3


def test_missing_key_is_not_counted():
    backend = _filled_backend()
    assert backend.delete_records([b"z"]) == 0  # z is not stored
    assert _keys(backend) == [b"a", b"b", b"c"]  # unchanged


def test_mixed_existing_and_missing_keys():
    backend = _filled_backend()
    assert backend.delete_records([b"a", b"y", b"z"]) == 1  # only a exists
    assert _keys(backend) == [b"b", b"c"]  # {a,b,c} - {a}


def test_duplicate_key_is_counted_once():
    backend = _filled_backend()
    assert backend.delete_records([b"a", b"a"]) == 1  # one record can be deleted only once
    assert _keys(backend) == [b"b", b"c"]


def test_second_deletion_returns_zero():
    backend = _filled_backend()
    assert backend.delete_records([b"a"]) == 1  # a exists
    assert backend.delete_records([b"a"]) == 0  # a is already gone


def test_accepts_one_shot_iterable():
    backend = _filled_backend()
    keys = (key for key in [b"a", b"b"])
    assert backend.delete_records(keys) == 2  # a + b = 2
    assert _keys(backend) == [b"c"]


def test_empty_iterable_deletes_nothing():
    backend = _filled_backend()
    assert backend.delete_records([]) == 0  # no keys named
    assert backend.count_records() == 3  # 3 - 0


def test_delete_in_named_namespace_only():
    backend = _filled_backend("first")
    backend.save_records([(b"a", b"10")], namespace="second")
    assert backend.delete_records([b"a"], namespace="first") == 1  # one a in "first"
    assert _keys(backend, "first") == [b"b", b"c"]
    assert _keys(backend, "second") == [b"a"]  # other namespace untouched


def test_default_namespace_delete_leaves_named_namespace():
    backend = _filled_backend()
    backend.save_records([(b"a", b"10")], namespace="other")
    assert backend.delete_records([b"a"]) == 1  # one a in the default namespace
    assert _keys(backend) == [b"b", b"c"]
    assert _keys(backend, "other") == [b"a"]


# NOT SETTLED: after open(namespace="x"), does namespace=None mean "x" or the root namespace? The class text says "default/root" without saying which applies when they differ.
