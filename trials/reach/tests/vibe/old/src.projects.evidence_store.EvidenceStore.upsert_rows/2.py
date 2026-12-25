import dataclasses
import datetime
import enum
import inspect
import types
import typing

import numpy as np
import pytest

from src.projects import evidence_store as es
from src.projects.evidence_store import EvidenceStore

# The documentation does not list EvidenceRow's fields, so they are read from
# the class itself rather than guessed. Only strategy_id and regime are named.
Row = es.EvidenceRow
HINTS = typing.get_type_hints(Row)
PARAMS = inspect.signature(Row).parameters


def _base_type(hint):
    """Strip Optional / Annotated wrappers from a type hint."""
    origin = typing.get_origin(hint)
    if origin is typing.Union or origin is getattr(types, "UnionType", None):
        options = [a for a in typing.get_args(hint) if a is not type(None)]
        if float in options:
            return float
        return _base_type(options[0])
    if hasattr(hint, "__metadata__"):
        return _base_type(hint.__origin__)
    return hint


FLOAT_FIELDS = [n for n in PARAMS if _base_type(HINTS[n]) is float]


def _sample(hint):
    hint = _base_type(hint)
    origin = typing.get_origin(hint)
    if origin is typing.Literal:
        return typing.get_args(hint)[0]
    if origin is not None:
        return origin()
    if isinstance(hint, type) and issubclass(hint, enum.Enum):
        return list(hint)[0]
    samples = {
        float: 0.5,
        int: 3,
        bool: False,
        str: "sample",
        datetime.datetime: datetime.datetime(2024, 1, 2, 3, 4, 5),
        datetime.date: datetime.date(2024, 1, 2),
    }
    if hint in samples:
        return samples[hint]
    return hint()


def _two_values(name, first, second):
    hint = _base_type(HINTS[name])
    if typing.get_origin(hint) is typing.Literal:
        return typing.get_args(hint)[:2]
    if isinstance(hint, type) and issubclass(hint, enum.Enum):
        return tuple(hint)[:2]
    return first, second


REGIME_A, REGIME_B = _two_values("regime", "bull", "bear")
STRAT_A, STRAT_B = _two_values("strategy_id", "alpha", "beta")


def make_row(strategy_id=STRAT_A, regime=REGIME_A, **overrides):
    values = {}
    for name, param in PARAMS.items():
        if name in FLOAT_FIELDS or param.default is inspect.Parameter.empty:
            if dataclasses.is_dataclass(Row) and not Row.__dataclass_fields__[name].init:
                continue
            values[name] = _sample(HINTS[name])
    values.update(strategy_id=strategy_id, regime=regime)
    values.update(overrides)
    return Row(**values)


@pytest.fixture
def store(tmp_path):
    return EvidenceStore(tmp_path / "evidence.db")


def only_row(store, strategy_id, regime):
    rows = store.get_rows(strategy_id=strategy_id, regime=regime)
    assert len(rows) == 1
    return rows[0]


def test_single_insert_returns_one_and_stores_row(store):
    row = make_row()
    assert store.upsert_rows([row]) == 1  # 1 row written
    assert store.row_count() == 1  # 0 existing + 1 new
    stored = only_row(store, STRAT_A, REGIME_A)
    assert stored.strategy_id == STRAT_A
    assert stored.regime == REGIME_A
    for name in FLOAT_FIELDS:
        assert getattr(stored, name) == pytest.approx(getattr(row, name))


def test_distinct_keys_are_all_written(store):
    rows = [
        make_row(STRAT_A, REGIME_A),
        make_row(STRAT_A, REGIME_B),
        make_row(STRAT_B, REGIME_A),
    ]
    assert store.upsert_rows(rows) == 3  # three rows in the batch
    assert store.row_count() == 3  # three distinct (strategy_id, regime) keys
    assert len(store.get_rows(strategy_id=STRAT_A)) == 2  # A/a, A/b
    assert len(store.get_rows(regime=REGIME_A)) == 2  # A/a, B/a


def test_tuple_input_is_accepted(store):
    rows = (make_row(STRAT_A), make_row(STRAT_B))
    assert store.upsert_rows(rows) == 2  # two rows in the sequence
    assert store.row_count() == 2  # two distinct keys


def test_existing_key_is_replaced_not_duplicated(store):
    store.upsert_rows([make_row()])
    updated = make_row(**{name: 0.25 for name in FLOAT_FIELDS})
    assert store.upsert_rows([updated]) == 1  # one row written by replacement
    assert store.row_count() == 1  # same key, so still 1
    stored = only_row(store, STRAT_A, REGIME_A)
    for name in FLOAT_FIELDS:
        assert getattr(stored, name) == pytest.approx(0.25)  # the new value


def test_upsert_preserves_unrelated_rows(store):
    store.upsert_rows([make_row(STRAT_A)])
    assert store.upsert_rows([make_row(STRAT_B)]) == 1  # only B written
    assert store.row_count() == 2  # A kept + B added
    only_row(store, STRAT_A, REGIME_A)
    only_row(store, STRAT_B, REGIME_A)


def test_mixed_insert_and_replace_counts_both(store):
    store.upsert_rows([make_row(STRAT_A)])
    assert store.upsert_rows([make_row(STRAT_A), make_row(STRAT_B)]) == 2  # 1 replaced + 1 inserted
    assert store.row_count() == 2  # 1 existing + 1 new


def test_duplicate_keys_in_one_batch_leave_one_row(store):
    store.upsert_rows([make_row(), make_row()])
    assert store.row_count() == 1  # one distinct key


def test_written_rows_persist_across_instances(tmp_path):
    path = tmp_path / "evidence.db"
    EvidenceStore(path).upsert_rows([make_row()])
    assert EvidenceStore(path).row_count() == 1  # the one row written


@pytest.mark.parametrize("field", FLOAT_FIELDS)
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_numeric_field_raises_and_is_not_stored(store, field, bad):
    with pytest.raises(ValueError):
        store.upsert_rows([make_row(**{field: float(bad)})])
    assert store.row_count() == 0  # the rejected row was not written


@pytest.mark.parametrize("field", FLOAT_FIELDS)
def test_non_finite_row_later_in_batch_raises(store, field):
    with pytest.raises(ValueError):
        store.upsert_rows([make_row(STRAT_A), make_row(STRAT_B, **{field: float(np.nan)})])
    assert store.get_rows(strategy_id=STRAT_B) == []  # the NaN row was not written


@pytest.mark.parametrize("field", FLOAT_FIELDS)
def test_rejected_replacement_keeps_previous_value(store, field):
    store.upsert_rows([make_row()])
    with pytest.raises(ValueError):
        store.upsert_rows([make_row(**{field: float(np.inf)})])
    stored = only_row(store, STRAT_A, REGIME_A)
    assert getattr(stored, field) == pytest.approx(0.5)  # original sample value

# NOT SETTLED: the return value when one batch repeats a (strategy_id, regime) key, should it count input rows or distinct rows stored?
# NOT SETTLED: whether valid rows in a batch that also has a NaN/Inf row are written before the ValueError, is the whole batch atomic?
