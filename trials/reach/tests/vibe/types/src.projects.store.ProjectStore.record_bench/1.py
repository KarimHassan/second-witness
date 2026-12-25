import dataclasses

import pytest

from src.projects.sdm_models import BenchCategory, BenchResult
from src.projects.store import ProjectStore


@pytest.fixture
def store(tmp_path):
    s = ProjectStore(tmp_path / "projects")
    yield s
    s.close()


def _idea_id(store, kind="factor", title="Momentum"):
    project = store.create_project("Bench project")
    return store.create_idea(project.id, kind=kind, title=title).id


def _result(idea_id, **overrides):
    values = dict(
        artifact_id=idea_id,
        bench_type="initial",
        ic_mean=0.05,
        ic_std=0.10,
        ir=0.50,
        ic_positive_ratio=0.60,
        t_stat=2.5,
        sharpe=1.2,
        annual_return=0.15,
        max_drawdown=-0.20,
        calmar=0.75,
        category=BenchCategory.ALIVE,
        train_start="2018-01-01",
        train_end="2019-12-31",
        test_start="2020-01-01",
        test_end="2020-12-31",
        run_dir="run_a",
    )
    values.update(overrides)
    return BenchResult(**values)


@pytest.mark.parametrize("kind", ["factor", "strategy"])
def test_record_returns_row_id_and_stores_values(store, kind):
    idea_id = _idea_id(store, kind=kind)
    row_id = store.record_bench(_result(idea_id))
    assert isinstance(row_id, int)
    stored = store.benches(idea_id)
    assert len(stored) == 1  # one call, one row
    assert stored[0].id == row_id
    assert stored[0].artifact_id == idea_id
    assert stored[0].bench_type == "initial"
    assert stored[0].ic_mean == pytest.approx(0.05)  # input value
    assert stored[0].sharpe == pytest.approx(1.2)  # input value
    assert stored[0].max_drawdown == pytest.approx(-0.20)  # input value
    assert stored[0].test_start == "2020-01-01"
    assert stored[0].test_end == "2020-12-31"


def test_without_once_identical_results_are_both_appended(store):
    idea_id = _idea_id(store)
    first = store.record_bench(_result(idea_id))
    second = store.record_bench(_result(idea_id))
    assert isinstance(first, int)
    assert isinstance(second, int)
    assert first != second
    assert len(store.benches(idea_id)) == 2  # 1 + 1 appended


def test_once_stores_a_new_measurement(store):
    idea_id = _idea_id(store)
    assert isinstance(store.record_bench(_result(idea_id), once=True), int)
    assert len(store.benches(idea_id)) == 1  # 0 + 1


def test_once_skips_identical_measurement(store):
    idea_id = _idea_id(store)
    store.record_bench(_result(idea_id), once=True)
    assert store.record_bench(_result(idea_id), once=True) is None
    assert len(store.benches(idea_id)) == 1  # 1 + 0 duplicate


@pytest.mark.parametrize(
    "overrides",
    [{"run_dir": "run_b"}, {"category": BenchCategory.NOISE}],
)
def test_once_ignores_run_dir_and_category(store, overrides):
    idea_id = _idea_id(store)
    store.record_bench(_result(idea_id), once=True)
    duplicate = _result(idea_id, **overrides)
    assert store.record_bench(duplicate, once=True) is None
    assert len(store.benches(idea_id)) == 1  # 1 + 0 duplicate


@pytest.mark.parametrize(
    "overrides",
    [
        {"train_start": "2017-01-01"},
        {"train_end": "2019-06-30"},
        {"test_start": "2020-02-01"},
        {"test_end": "2021-12-31"},
    ],
)
def test_once_stores_result_with_different_window(store, overrides):
    idea_id = _idea_id(store)
    store.record_bench(_result(idea_id), once=True)
    other = _result(idea_id, **overrides)
    assert isinstance(store.record_bench(other, once=True), int)
    assert len(store.benches(idea_id)) == 2  # different window: 1 + 1


def test_once_stores_result_with_different_metrics(store):
    idea_id = _idea_id(store)
    base = _result(idea_id)
    store.record_bench(base, once=True)
    other = dataclasses.replace(
        base,
        ic_mean=0.02,
        ic_std=0.20,
        ir=0.10,
        ic_positive_ratio=0.45,
        t_stat=0.4,
        sharpe=0.3,
        annual_return=0.04,
        max_drawdown=-0.40,
        calmar=0.10,
    )
    assert isinstance(store.record_bench(other, once=True), int)
    assert len(store.benches(idea_id)) == 2  # different metrics: 1 + 1


def test_once_is_scoped_to_the_idea(store):
    first_id = _idea_id(store, title="First")
    second_id = _idea_id(store, title="Second")
    store.record_bench(_result(first_id), once=True)
    assert isinstance(store.record_bench(_result(second_id), once=True), int)
    assert len(store.benches(first_id)) == 1  # only its own result
    assert len(store.benches(second_id)) == 1  # only its own result


def test_recorded_result_survives_reopening_the_store(tmp_path):
    root = tmp_path / "projects"
    first = ProjectStore(root)
    idea_id = _idea_id(first)
    first.record_bench(_result(idea_id))
    first.close()
    second = ProjectStore(root)
    try:
        assert len(second.benches(idea_id)) == 1  # the one recorded
        assert second.record_bench(_result(idea_id), once=True) is None
    finally:
        second.close()


def test_missing_idea_raises_key_error(store):
    with pytest.raises(KeyError):
        store.record_bench(_result("no_such_idea"))


def test_unknown_bench_type_raises_value_error(store):
    idea_id = _idea_id(store)
    with pytest.raises(ValueError):
        store.record_bench(_result(idea_id, bench_type="not_a_bench_type"))
    assert store.benches(idea_id) == []  # rejected, nothing stored


def test_hypothesis_idea_raises_value_error(store):
    idea_id = _idea_id(store, kind="hypothesis")
    with pytest.raises(ValueError):
        store.record_bench(_result(idea_id))


# NOT SETTLED: "same metrics" names neither the fields compared nor a tolerance; which metric fields count, and are floats compared exactly or after rounding?
# NOT SETTLED: a launch_sha256 may differ from the idea's current definition; is such a result stored, and which definition does `once` compare it against?
