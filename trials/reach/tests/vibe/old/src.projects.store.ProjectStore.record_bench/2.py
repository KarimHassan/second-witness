import dataclasses
import datetime as dt
import enum
import inspect
import sys
import types
import typing

import numpy as np
import pytest

from src.projects.store import ProjectStore

# The result type is taken from the method's own annotation.
BenchResult = typing.get_type_hints(ProjectStore.record_bench)["result"]

# The documentation names these quantities but not the field names or formats of
# BenchResult, so the helpers below read them from the class itself.
PARAMS = inspect.signature(BenchResult).parameters
HINTS = typing.get_type_hints(BenchResult)


def _unwrap(tp):
    if typing.get_origin(tp) in (typing.Union, getattr(types, "UnionType", typing.Union)):
        return next(a for a in typing.get_args(tp) if a is not type(None))
    return tp


def _sample(name, tp):
    tp = _unwrap(tp)
    origin = typing.get_origin(tp) or tp
    if origin is typing.Literal:
        return typing.get_args(tp)[0]
    if isinstance(origin, type):
        if issubclass(origin, enum.Enum):
            return list(origin)[0]
        if issubclass(origin, bool):
            return False
        if issubclass(origin, int):
            return 1
        if issubclass(origin, float):
            return 0.5
        if issubclass(origin, dt.datetime):
            return dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)
        if issubclass(origin, dt.date):
            return dt.date(2024, 1, 2)
        if issubclass(origin, dict):
            return {}
        if issubclass(origin, (list, tuple)):
            return origin()
    return f"sample-{name}"


def _window(name, start, end):
    tp = _unwrap(HINTS.get(name, str))
    origin = typing.get_origin(tp) or tp
    if origin is str:
        return f"{start}/{end}"
    if origin is list:
        return [start, end]
    if origin is dict:
        return {"start": start, "end": end}
    if dataclasses.is_dataclass(origin):
        return origin(start, end)
    return (start, end)


def _bench_types():
    tp = _unwrap(HINTS.get("bench_type", str))
    if typing.get_origin(tp) is typing.Literal:
        return list(typing.get_args(tp))
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return list(tp)
    for module_name in (ProjectStore.__module__, BenchResult.__module__):
        for name, value in vars(sys.modules[module_name]).items():
            if "BENCH_TYPE" in name.upper() and isinstance(value, (tuple, list, set, frozenset, dict)):
                return sorted(value, key=str)
    default = PARAMS["bench_type"].default
    return [] if default is inspect.Parameter.empty else [default]


def _make(idea_id, *, sharpe=1.25, train_end="2021-12-31", test_end="2023-12-31",
          run_dir="runs/a", category=None, bench_type=None):
    values = {"artifact_id": idea_id}
    for name, param in PARAMS.items():
        if name not in values and param.default is inspect.Parameter.empty:
            values[name] = _sample(name, HINTS.get(name, str))
    if "metrics" in PARAMS:
        values["metrics"] = {"sharpe": float(np.float64(sharpe))}
    else:
        metric = next(n for n in ("sharpe", "ic_mean", "ic", "total_return") if n in PARAMS)
        values[metric] = float(np.float64(sharpe))
    windows = {
        "train_window": ("2020-01-01", train_end),
        "train_period": ("2020-01-01", train_end),
        "test_window": ("2022-01-01", test_end),
        "test_period": ("2022-01-01", test_end),
    }
    for name, (start, end) in windows.items():
        if name in PARAMS:
            values[name] = _window(name, start, end)
    for name, value in {"train_start": "2020-01-01", "train_end": train_end,
                        "test_start": "2022-01-01", "test_end": test_end}.items():
        if name in PARAMS:
            values[name] = value
    if "run_dir" in PARAMS:
        values["run_dir"] = run_dir
    if category is not None and "category" in PARAMS:
        values["category"] = category
    if bench_type is not None:
        values["bench_type"] = bench_type
    elif "bench_type" in PARAMS and _bench_types():
        values["bench_type"] = _bench_types()[0]
    return BenchResult(**values)


def _id(record, *names):
    return next(getattr(record, n) for n in names if hasattr(record, n))


@pytest.fixture
def store(tmp_path):
    instance = ProjectStore(tmp_path / "projects")
    yield instance
    instance.close()


@pytest.fixture
def project_id(store):
    return _id(store.create_project("bench tests"), "project_id", "id")


def _idea(store, project_id, kind="factor", title="momentum"):
    idea = store.create_idea(project_id, kind=kind, title=title)
    return _id(idea, "idea_id", "artifact_id", "id")


@pytest.fixture
def idea_id(store, project_id):
    return _idea(store, project_id)


def test_record_returns_row_id_and_stores_one_result(store, idea_id):
    row = store.record_bench(_make(idea_id))
    assert isinstance(row, int)
    assert len(store.benches(idea_id)) == 1  # 0 before + 1 append = 1


def test_strategy_idea_accepts_results(store, project_id):
    strategy = _idea(store, project_id, kind="strategy")
    assert isinstance(store.record_bench(_make(strategy)), int)
    assert len(store.benches(strategy)) == 1  # one append


def test_without_once_identical_measurement_is_appended_again(store, idea_id):
    first = store.record_bench(_make(idea_id))
    second = store.record_bench(_make(idea_id))
    assert isinstance(first, int) and isinstance(second, int)
    assert first != second
    assert len(store.benches(idea_id)) == 2  # 1 + 1 = 2


def test_once_stores_a_new_measurement(store, idea_id):
    assert isinstance(store.record_bench(_make(idea_id), once=True), int)
    assert len(store.benches(idea_id)) == 1  # nothing to duplicate


def test_once_skips_identical_measurement(store, idea_id):
    store.record_bench(_make(idea_id), once=True)
    assert store.record_bench(_make(idea_id), once=True) is None
    assert len(store.benches(idea_id)) == 1  # 1 stored + 0 for the duplicate


def test_once_ignores_run_directory(store, idea_id):
    store.record_bench(_make(idea_id, run_dir="runs/a"), once=True)
    assert store.record_bench(_make(idea_id, run_dir="runs/b"), once=True) is None
    assert len(store.benches(idea_id)) == 1  # same windows and metrics


def test_once_ignores_category(store, idea_id):
    if "category" not in PARAMS:
        pytest.skip("BenchResult has no category field")
    tp = _unwrap(HINTS.get("category", str))
    if typing.get_origin(tp) is typing.Literal:
        first, second = typing.get_args(tp)[:2]
    elif isinstance(tp, type) and issubclass(tp, enum.Enum):
        first, second = list(tp)[:2]
    else:
        first, second = "alpha", "beta"
    store.record_bench(_make(idea_id, category=first), once=True)
    assert store.record_bench(_make(idea_id, category=second), once=True) is None
    assert len(store.benches(idea_id)) == 1  # category is not part of identity


def test_once_ignores_bench_type(store, idea_id):
    kinds = _bench_types()
    if len(kinds) < 2:
        pytest.skip("fewer than two bench types can be discovered")
    store.record_bench(_make(idea_id, bench_type=kinds[0]), once=True)
    assert store.record_bench(_make(idea_id, bench_type=kinds[1]), once=True) is None
    assert len(store.benches(idea_id)) == 1  # bench type is not part of identity


@pytest.mark.parametrize(
    "change",
    [{"sharpe": 2.5}, {"train_end": "2021-06-30"}, {"test_end": "2023-06-30"}],
)
def test_once_stores_measurement_with_different_metrics_or_windows(store, idea_id, change):
    store.record_bench(_make(idea_id), once=True)
    assert isinstance(store.record_bench(_make(idea_id, **change), once=True), int)
    assert len(store.benches(idea_id)) == 2  # 1 + 1 distinct measurement = 2


def test_once_deduplicates_per_idea(store, project_id):
    first = _idea(store, project_id, title="first")
    second = _idea(store, project_id, title="second")
    store.record_bench(_make(first), once=True)
    assert isinstance(store.record_bench(_make(second), once=True), int)
    assert len(store.benches(first)) == 1  # its own append only
    assert len(store.benches(second)) == 1  # its own append only


def test_stored_measurement_is_reported_as_held(store, idea_id):
    result = _make(idea_id)
    assert store.has_bench_result(result) is False
    store.record_bench(result)
    assert store.has_bench_result(result) is True


def test_missing_idea_raises_key_error(store):
    with pytest.raises(KeyError):
        store.record_bench(_make("no-such-idea"))


def test_hypothesis_idea_raises_value_error(store, project_id):
    hypothesis = _idea(store, project_id, kind="hypothesis")
    result = _make(hypothesis)
    with pytest.raises(ValueError):
        store.record_bench(result)
    assert len(store.benches(hypothesis)) == 0  # rejected, so nothing appended


def test_unknown_bench_type_raises_value_error(store, idea_id):
    result = _make(idea_id)
    # Set after construction so that the store, not the constructor, is tested.
    object.__setattr__(result, "bench_type", "definitely-not-a-bench-type")
    with pytest.raises(ValueError):
        store.record_bench(result)
    assert len(store.benches(idea_id)) == 0  # rejected, so nothing appended


# NOT SETTLED: "same metrics" does not say whether floats must match exactly, or whether an added or missing metric makes a new measurement; what comparison is meant?
# NOT SETTLED: "idea definition" is not defined; which idea fields, when changed, allow once=True to store the same measurement again?
