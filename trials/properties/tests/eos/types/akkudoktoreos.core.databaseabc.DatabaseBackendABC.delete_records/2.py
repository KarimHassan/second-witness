# delete_records is exercised only as inherited from DatabaseBackendABC: the test subclass
# supplies in-memory storage for the other methods and deliberately does not override it.
# If the base method is abstract, these tests fail: there is then no base behaviour to verify,
# and a concrete backend has to be tested instead.
import pytest

from akkudoktoreos.core.databaseabc import DatabaseBackendABC


def make_backend():
    """Return a fresh in-memory backend. A new class per call avoids shared singleton state."""

    class MemoryBackend(DatabaseBackendABC):
        def _space(self, namespace):
            return self._store.setdefault(namespace, {})

        def provider_id(self):
            return "memory-test"

        def open(self, *, namespace=None):
            self.default_namespace = namespace
            self._is_open = True

        def close(self):
            self._is_open = False

        def flush(self, *, namespace=None):
            pass

        def set_metadata(self, metadata, *, namespace=None):
            self._meta[namespace] = metadata

        def get_metadata(self, *, namespace=None):
            return self._meta.get(namespace)

        def save_records(self, records, *, namespace=None):
            records = list(records)
            self._space(namespace).update(records)
            return len(records)

        def iterate_records(self, start_key=None, end_key=None, *, namespace=None, reverse=False):
            for key, value in sorted(self._space(namespace).items(), reverse=reverse):
                if (start_key is None or key >= start_key) and (end_key is None or key < end_key):
                    yield key, value

        def count_records(self, start_key=None, end_key=None, *, namespace=None):
            return len(list(self.iterate_records(start_key, end_key, namespace=namespace)))

        def get_key_range(self, *, namespace=None):
            keys = sorted(self._space(namespace))
            return (keys[0], keys[-1]) if keys else (None, None)

        def get_backend_stats(self, *, namespace=None):
            return {}

    assert "delete_records" not in MemoryBackend.__abstractmethods__, (
        "delete_records is abstract in DatabaseBackendABC; test a concrete backend"
    )
    backend = MemoryBackend()
    backend._store = {}
    backend._meta = {}
    backend.open()
    return backend


RECORDS = [(b"a", b"1"), (b"b", b"2"), (b"c", b"3")]


@pytest.fixture
def backend():
    instance = make_backend()
    instance.save_records(RECORDS)
    return instance


def remaining(backend, namespace=None):
    return list(backend.iterate_records(namespace=namespace))


def test_delete_single_record(backend):
    assert backend.delete_records([b"b"]) == 1  # only b is deleted
    assert remaining(backend) == [(b"a", b"1"), (b"c", b"3")]


def test_delete_all_records(backend):
    assert backend.delete_records([b"a", b"b", b"c"]) == 3  # 1 + 1 + 1
    assert remaining(backend) == []


def test_missing_key_is_not_counted(backend):
    assert backend.delete_records([b"x"]) == 0  # nothing actually deleted
    assert remaining(backend) == RECORDS


def test_mixed_existing_and_missing_keys(backend):
    assert backend.delete_records([b"a", b"x", b"c", b"y"]) == 2  # a, c; x and y are absent
    assert remaining(backend) == [(b"b", b"2")]


def test_duplicate_key_counted_once(backend):
    assert backend.delete_records([b"a", b"a"]) == 1  # one record can be deleted only once
    assert remaining(backend) == [(b"b", b"2"), (b"c", b"3")]


def test_repeated_call_deletes_nothing(backend):
    assert backend.delete_records([b"a"]) == 1  # a existed
    assert backend.delete_records([b"a"]) == 0  # a is already gone


def test_accepts_one_shot_iterable(backend):
    keys = (key for key in [b"a", b"b"])
    assert backend.delete_records(keys) == 2  # a and b
    assert remaining(backend) == [(b"c", b"3")]


def test_empty_keys(backend):
    assert backend.delete_records([]) == 0  # no keys, no deletions
    assert remaining(backend) == RECORDS


def test_delete_only_in_given_namespace(backend):
    backend.save_records(RECORDS, namespace="first")
    backend.save_records(RECORDS, namespace="second")
    assert backend.delete_records([b"a"], namespace="first") == 1  # one record in "first"
    assert remaining(backend, "first") == [(b"b", b"2"), (b"c", b"3")]
    assert remaining(backend, "second") == RECORDS
    assert remaining(backend) == RECORDS


def test_default_namespace_leaves_named_namespace(backend):
    backend.save_records(RECORDS, namespace="other")
    assert backend.delete_records([b"a"]) == 1  # one record in the default namespace
    assert remaining(backend, "other") == RECORDS


def test_key_present_only_in_other_namespace_is_not_counted(backend):
    backend.save_records([(b"z", b"26")], namespace="other")
    assert backend.delete_records([b"z"]) == 0  # z is not in the default namespace
    assert remaining(backend, "other") == [(b"z", b"26")]

# NOT SETTLED: after open(namespace="x"), should delete_records(namespace=None) delete from "x" (the default set by open) or from the root namespace ("default/root")?
