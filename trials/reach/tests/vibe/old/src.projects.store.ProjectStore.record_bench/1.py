# record_bench tests, written from the documentation alone.
# The BenchResult schema was not given, so its fields are read at run time.
# A test skips, with a reason, when a field it needs cannot be identified.
import dataclasses
import datetime as dt
import enum
import inspect
import sys
import types
import typing
from pathlib import Path

import pytest

from src.projects import store as store_module
from src.projects.store import ProjectStore

BenchResult = store_module.BenchResult
PARAMS = inspect.signature(BenchResult).parameters
HINTS = typing.get_type_hints(BenchResult)


def _unwrap(hint):
    union_types = [typing.Union, getattr(types, "UnionType", typing.Union)]
    if typing.get_origin(hint) in union_types:
        return next(a for a in typing.get_args(hint) if a is not type(None))
    if typing.get_origin(hint) is typing.Annotated:
        return typing.get_args(hint)[0]
    return hint


def _value(name, hint):
    hint = _unwrap(hint)
    origin = typing.get_origin(hint) or hint
    if origin is typing.Literal:
        return typing.get_args(hint)[0]
    if inspect.isclass(origin):
        if issubclass(origin, enum.Enum):
            return next(iter(origin))
        if origin is bool:
            return False
        if origin is int:
            return 1
        if origin is float:
            return 1.0
        if issubclass(origin, dt.datetime):
            return dt.datetime(2022, 1, 3, tzinfo=dt.timezone.utc)
        if issubclass(origin, dt.date):
            return dt.date(2022, 1, 3)
        if issubclass(origin, Path):
            return Path("runs/a")
        if origin is str:
            is_date = any(k in name for k in ("start", "end", "date", "_at"))
            return "2022-01-03" if is_date else "x"
        if dataclasses.is_dataclass(origin) or hasattr(origin, "model_fields"):
            hints = typing.get_type_hints(origin)
            return origin(**{
                n: _value(n, hints.get(n, str))
                for n, p in inspect.signature(origin).parameters.items()
                if p.default is inspect.Parameter.empty
            })
        if issubclass(origin, (dict, typing.Mapping)):
            return {}
        if issubclass(origin, tuple):
            return ()
        if issubclass(origin, (set, frozenset)):
            return set()
        if issubclass(origin, typing.Sequence):
            return []
    return "x"


def _bench_types():
    hint = _unwrap(HINTS.get("bench_type", str))
    if typing.get_origin(hint) is typing.Literal:
        return list(typing.get_args(hint))
    if inspect.isclass(hint) and issubclass(hint, enum.Enum):
        return list(hint)
    for module in (store_module, sys.modules[BenchResult.__module__]):
        for name, value in vars(module).items():
            if "BENCH" in name and "TYPE" in name:
                if isinstance(value, (tuple, list, set, frozenset, dict)):
                    return sorted(value, key=str)
    param = PARAMS.get("bench_type")
    if param is not None and isinstance(param.default, str):
        return [param.default]
    return []


def _window_fields():
    return [n for n in PARAMS if "train" in n or "test" in n]


def _window_value(name, year):
    hint = _unwrap(HINTS.get(name, str))
    origin = typing.get_origin(hint) or hint
    first, last = f"{year}-01-01", f"{year}-12-31"
    if origin in (tuple, list):
        return origin([first, last])
    if origin is dict:
        return {"start": first, "end": last}
    if origin is str:
        if "start" in name:
            return first
        if "end" in name:
            return last
        return f"{first}:{last}"
    if origin is dt.date:
        return dt.date(year, 12, 31) if "end" in name else dt.date(year, 1, 1)
    pytest.skip(f"cannot build a window value for field {name}")


def _result(idea_id, **over):
    values = {
        n: _value(n, HINTS.get(n, str))
        for n, p in PARAMS.items()
        if p.default is inspect.Parameter.empty
    }
    for name in _window_fields():
        values[name] = _window_value(name, 2020 if "train" in name else 2021)
    if "metrics" in PARAMS:
        values["metrics"] = {"ic_mean": 0.05}
    if "bench_type" in PARAMS:
        known = _bench_types()
        if not known:
            pytest.skip("no valid bench type could be identified")
        values["bench_type"] = known[0]
    values["artifact_id"] = idea_id
    values.update(over)
    return BenchResult(**values)


@pytest.fixture
def store(tmp_path):
    s = ProjectStore(tmp_path / "projects")
    yield s
    s.close()


def _idea(store, kind="factor", title="momentum"):
    project = store.create_project("p")
    return store.create_idea(project.id, kind=kind, title=title)


def test_record_returns_row_id_and_result_is_listed(store):
    idea = _idea(store)
    row = store.record_bench(_result(idea.id))
    assert isinstance(row, int)
    listed = store.benches(idea.id)
    assert len(listed) == 1  # 0 before + 1 append = 1
    assert listed[0].artifact_id == idea.id


def test_without_once_identical_results_are_both_appended(store):
    idea = _idea(store)
    first = store.record_bench(_result(idea.id))
    second = store.record_bench(_result(idea.id))
    assert isinstance(first, int) and isinstance(second, int)
    assert first != second
    assert len(store.benches(idea.id)) == 2  # 1 + 1 = 2


def test_once_stores_a_first_measurement(store):
    idea = _idea(store)
    assert isinstance(store.record_bench(_result(idea.id), once=True), int)
    assert len(store.benches(idea.id)) == 1  # 0 + 1 = 1


def test_once_skips_identical_measurement(store):
    idea = _idea(store)
    store.record_bench(_result(idea.id), once=True)
    assert store.record_bench(_result(idea.id), once=True) is None
    assert len(store.benches(idea.id)) == 1  # 1 + 0 skipped = 1


def test_once_skips_same_launch_definition(store):
    idea = _idea(store)
    sha = "a" * 64
    store.record_bench(_result(idea.id), once=True, launch_sha256=sha)
    again = store.record_bench(_result(idea.id), once=True, launch_sha256=sha)
    assert again is None
    assert len(store.benches(idea.id)) == 1  # 1 + 0 = 1


def test_once_ignores_run_directory(store):
    names = [n for n in PARAMS if "run_dir" in n]
    if not names:
        pytest.skip("BenchResult has no run directory field")
    idea = _idea(store)
    store.record_bench(_result(idea.id, **{names[0]: "runs/a"}), once=True)
    other = _result(idea.id, **{names[0]: "runs/b"})
    assert store.record_bench(other, once=True) is None
    assert len(store.benches(idea.id)) == 1  # 1 + 0 = 1


def test_once_ignores_category(store):
    if "category" not in PARAMS:
        pytest.skip("BenchResult has no category field")
    idea = _idea(store)
    store.record_bench(_result(idea.id, category="alpha"), once=True)
    other = _result(idea.id, category="beta")
    assert store.record_bench(other, once=True) is None
    assert len(store.benches(idea.id)) == 1  # 1 + 0 = 1


def test_once_ignores_bench_type(store):
    known = _bench_types()
    if "bench_type" not in PARAMS or len(known) < 2:
        pytest.skip("two valid bench types could not be identified")
    idea = _idea(store)
    store.record_bench(_result(idea.id, bench_type=known[0]), once=True)
    other = _result(idea.id, bench_type=known[1])
    assert store.record_bench(other, once=True) is None
    assert len(store.benches(idea.id)) == 1  # 1 + 0 = 1


def test_once_stores_different_metrics(store):
    if "metrics" not in PARAMS:
        pytest.skip("BenchResult has no metrics field")
    idea = _idea(store)
    store.record_bench(_result(idea.id), once=True)
    other = _result(idea.id, metrics={"ic_mean": 0.09})
    assert isinstance(store.record_bench(other, once=True), int)
    assert len(store.benches(idea.id)) == 2  # 1 + 1 = 2


@pytest.mark.parametrize("window", ["train", "test"])
def test_once_stores_different_window(store, window):
    names = [n for n in _window_fields() if window in n]
    if not names:
        pytest.skip(f"BenchResult has no {window} window field")
    idea = _idea(store)
    store.record_bench(_result(idea.id), once=True)
    changed = {n: _window_value(n, 2018) for n in names}
    row = store.record_bench(_result(idea.id, **changed), once=True)
    assert isinstance(row, int)
    assert len(store.benches(idea.id)) == 2  # 1 + 1 = 2


def test_once_is_scoped_to_the_idea(store):
    first = _idea(store, title="first")
    second = _idea(store, title="second")
    store.record_bench(_result(first.id), once=True)
    assert isinstance(store.record_bench(_result(second.id), once=True), int)
    assert len(store.benches(first.id)) == 1  # its own single append
    assert len(store.benches(second.id)) == 1  # its own single append


def test_strategy_idea_is_accepted(store):
    idea = _idea(store, kind="strategy")
    assert isinstance(store.record_bench(_result(idea.id)), int)
    assert len(store.benches(idea.id)) == 1  # 0 + 1 = 1


def test_missing_idea_raises_key_error(store):
    result = _result("no-such-idea")
    with pytest.raises(KeyError):
        store.record_bench(result)


def test_hypothesis_idea_raises_value_error(store):
    idea = _idea(store, kind="hypothesis")
    result = _result(idea.id)
    with pytest.raises(ValueError):
        store.record_bench(result)
    assert store.benches(idea.id) == []  # rejected, so 0 stored


def test_unknown_bench_type_raises_value_error(store):
    if "bench_type" not in PARAMS:
        pytest.skip("BenchResult has no bench_type field")
    idea = _idea(store)
    with pytest.raises(ValueError):
        store.record_bench(_result(idea.id, bench_type="no_such_bench_type"))
    assert store.benches(idea.id) == []  # rejected, so 0 stored


def test_recorded_result_survives_reopen_and_index_rebuild(tmp_path):
    root = tmp_path / "projects"
    first = ProjectStore(root)
    idea = _idea(first)
    first.record_bench(_result(idea.id))
    first.close()
    second = ProjectStore(root)
    try:
        second.rebuild_index()
        assert len(second.benches(idea.id)) == 1  # the 1 append persisted
        assert second.record_bench(_result(idea.id), once=True) is None
    finally:
        second.close()


# NOT SETTLED: "same metrics" does not say how floats are compared; must they be exactly equal, or equal within a tolerance or rounding?
# NOT SETTLED: it is unclear when a result is "unversioned"; if launch_sha256 is omitted, is it stored without a definition or stamped with the idea's current one?
