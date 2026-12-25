import dataclasses

import pytest

from src.projects.sdm_models import BenchCategory, BenchResult
from src.projects.store import ProjectStore


def _find_id(record, lookup):
    """Find the record's own id using only public lookups, not attribute names."""
    if dataclasses.is_dataclass(record):
        values = [getattr(record, f.name) for f in dataclasses.fields(record)]
    else:
        values = list(vars(record).values())
    for value in values:
        if isinstance(value, str) and value:
            try:
                found = lookup(value)
            except Exception:
                continue
            if found is not None:
                return value
    raise AssertionError("could not determine the record id")


def _new_idea(store, kind="factor", title="Momentum"):
    project = store.create_project("Bench project")
    project_id = _find_id(project, store.get_project)
    idea = store.create_idea(project_id, kind=kind, title=title)
    return _find_id(idea, store.get_idea)


def _result(idea_id, **overrides):
    values = dict(
        artifact_id=idea_id,
        bench_type="initial",
        ic_mean=0.05,
        ic_std=0.10,
        ir=0.5,
        sharpe=1.25,
        annual_return=0.12,
        max_drawdown=-0.08,
        train_start="2018-01-01",
        train_end="2020-12-31",
        test_start="2021-01-01",
        test_end="2022-12-31",
        run_dir="run_a",
    )
    values.update(overrides)
    return BenchResult(**values)


@pytest.fixture
def store(tmp_path):
    opened = ProjectStore(tmp_path)
    yield opened
    opened.close()


@pytest.fixture
def idea_id(store):
    return _new_idea(store)


def test_record_returns_row_id_and_stores_measurement(store, idea_id):
    row_id = store.record_bench(_result(idea_id))
    assert isinstance(row_id, int)
    rows = store.benches(idea_id)
    assert len(rows) == 1  # one append to an empty history: 0 + 1
    row = rows[0]
    assert row.id == row_id
    assert row.artifact_id == idea_id
    assert row.ic_mean == pytest.approx(0.05)  # stored as given
    assert row.sharpe == pytest.approx(1.25)  # stored as given
    assert row.max_drawdown == pytest.approx(-0.08)  # stored as given
    assert (row.train_start, row.train_end) == ("2018-01-01", "2020-12-31")
    assert (row.test_start, row.test_end) == ("2021-01-01", "2022-12-31")


def test_strategy_idea_accepts_bench_result(store):
    strategy_id = _new_idea(store, kind="strategy", title="Trend")
    assert store.record_bench(_result(strategy_id)) is not None
    assert len(store.benches(strategy_id)) == 1  # 0 + 1


def test_without_once_identical_measurements_are_both_appended(store, idea_id):
    first = store.record_bench(_result(idea_id))
    second = store.record_bench(_result(idea_id))
    assert first is not None and second is not None
    assert first != second
    assert len(store.benches(idea_id)) == 2  # 1 + 1


def test_once_stores_a_new_measurement(store, idea_id):
    assert store.record_bench(_result(idea_id), once=True) is not None
    assert len(store.benches(idea_id)) == 1  # 0 + 1


def test_once_skips_exact_duplicate(store, idea_id):
    store.record_bench(_result(idea_id), once=True)
    assert store.record_bench(_result(idea_id), once=True) is None
    assert len(store.benches(idea_id)) == 1  # 1 + 0


def test_once_skips_duplicate_of_result_stored_without_once(store, idea_id):
    store.record_bench(_result(idea_id))
    assert store.record_bench(_result(idea_id), once=True) is None
    assert len(store.benches(idea_id)) == 1  # 1 + 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"run_dir": "run_b"},
        {"category": BenchCategory.DEAD},
        {"run_dir": "run_b", "category": BenchCategory.NOISE},
    ],
)
def test_once_ignores_run_dir_and_category(store, idea_id, overrides):
    store.record_bench(_result(idea_id, category=BenchCategory.ALIVE), once=True)
    again = _result(idea_id, **{"category": BenchCategory.ALIVE, **overrides})
    assert store.record_bench(again, once=True) is None
    assert len(store.benches(idea_id)) == 1  # 1 + 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"train_start": "2017-01-01"},
        {"train_end": "2020-06-30"},
        {"test_start": "2021-07-01"},
        {"test_end": "2023-12-31"},
        {"ic_mean": 0.09},
        {"sharpe": 2.5},
    ],
)
def test_once_stores_when_window_or_metric_differs(store, idea_id, overrides):
    first = store.record_bench(_result(idea_id), once=True)
    second = store.record_bench(_result(idea_id, **overrides), once=True)
    assert second is not None
    assert second != first
    assert len(store.benches(idea_id)) == 2  # 1 + 1


def test_once_deduplicates_per_idea(store, idea_id):
    other_id = _new_idea(store, title="Value")
    assert store.record_bench(_result(idea_id), once=True) is not None
    assert store.record_bench(_result(other_id), once=True) is not None
    assert len(store.benches(idea_id)) == 1  # its own single row
    assert len(store.benches(other_id)) == 1  # its own single row


def test_once_skips_duplicate_under_same_definition(store, idea_id):
    digest = "a" * 64
    store.record_bench(_result(idea_id), once=True, launch_sha256=digest)
    again = store.record_bench(_result(idea_id), once=True, launch_sha256=digest)
    assert again is None
    assert len(store.benches(idea_id)) == 1  # 1 + 0


def test_once_stores_same_metrics_under_another_definition(store, idea_id):
    store.record_bench(_result(idea_id), once=True, launch_sha256="a" * 64)
    second = store.record_bench(_result(idea_id), once=True, launch_sha256="b" * 64)
    assert second is not None
    assert len(store.benches(idea_id)) == 2  # one row per definition: 1 + 1


def test_measurement_survives_index_deletion(tmp_path):
    first_store = ProjectStore(tmp_path)
    idea_id = _new_idea(first_store)
    first_store.record_bench(_result(idea_id))
    first_store.close()
    (tmp_path / "index.db").unlink(missing_ok=True)

    reopened = ProjectStore(tmp_path)
    try:
        assert len(reopened.benches(idea_id)) == 1  # nothing lost: 1
        assert reopened.record_bench(_result(idea_id), once=True) is None
        assert len(reopened.benches(idea_id)) == 1  # 1 + 0
    finally:
        reopened.close()


def test_missing_idea_raises_key_error(store):
    with pytest.raises(KeyError):
        store.record_bench(_result("no_such_idea"))


def test_unknown_bench_type_raises_value_error(store, idea_id):
    with pytest.raises(ValueError):
        store.record_bench(_result(idea_id, bench_type="not_a_bench_type"))
    assert len(store.benches(idea_id)) == 0  # rejected: 0 + 0


def test_hypothesis_idea_raises_value_error(store):
    hypothesis_id = _new_idea(store, kind="hypothesis", title="Why momentum")
    with pytest.raises(ValueError):
        store.record_bench(_result(hypothesis_id))
    assert len(store.benches(hypothesis_id)) == 0  # rejected: 0 + 0


# NOT SETTLED: "same metrics" names no field list or tolerance. Which BenchResult fields are compared, and do floats differing only by rounding noise count as the same?
# NOT SETTLED: the definition can come from `launch_sha256` or `result.launch_sha256`. Which one wins when they differ, and is a result with neither stamped with the current definition or left unversioned?
