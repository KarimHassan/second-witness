import dataclasses
import datetime
import enum
import math
import types
import typing

import numpy as np
import pytest

from src.projects.evidence_store import EvidenceRow, EvidenceStore


def _field_names():
    if dataclasses.is_dataclass(EvidenceRow):
        return [f.name for f in dataclasses.fields(EvidenceRow) if f.init]
    if hasattr(EvidenceRow, "model_fields"):
        return list(EvidenceRow.model_fields)
    return list(EvidenceRow._fields)


HINTS = typing.get_type_hints(EvidenceRow)
NAMES = _field_names()


def _options(hint):
    if typing.get_origin(hint) is typing.Annotated:
        return _options(typing.get_args(hint)[0])
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        return [t for a in typing.get_args(hint) if a is not type(None) for t in _options(a)]
    return [hint]


FLOAT_FIELDS = [n for n in NAMES if float in _options(HINTS[n])]
INT_FIELDS = [n for n in NAMES if int in _options(HINTS[n])]


def _value(hint):
    options = _options(hint)
    if float in options:
        return 0.5
    t = options[0]
    origin = typing.get_origin(t)
    if origin is typing.Literal:
        return typing.get_args(t)[0]
    if origin is not None:
        return origin()
    if isinstance(t, type) and issubclass(t, enum.Enum):
        return list(t)[0]
    samples = {
        int: 10,
        bool: False,
        str: "2024-01-01",
        datetime.datetime: datetime.datetime(2024, 1, 1),
        datetime.date: datetime.date(2024, 1, 1),
    }
    return samples[t] if t in samples else t()


def _row(strategy_id="alpha", regime="bull", **overrides):
    values = {n: _value(HINTS[n]) for n in NAMES}
    values["strategy_id"] = strategy_id
    values["regime"] = regime
    values.update(overrides)
    return EvidenceRow(**values)


def _store(tmp_path):
    return EvidenceStore(db_path=tmp_path / "evidence.db")


def _assert_same(actual, expected):
    assert actual.strategy_id == expected.strategy_id
    assert actual.regime == expected.regime
    for name in FLOAT_FIELDS + INT_FIELDS:
        want = getattr(expected, name)
        got = getattr(actual, name)
        if want is None:
            assert got is None
        else:
            assert got == pytest.approx(want), name


def test_insert_returns_number_written(tmp_path):
    store = _store(tmp_path)
    rows = [_row("alpha", "bull"), _row("alpha", "bear"), _row("beta", "bull")]
    assert store.upsert_rows(rows) == 3  # three distinct keys
    assert store.row_count() == 3  # 0 + 3


def test_inserted_values_round_trip(tmp_path):
    store = _store(tmp_path)
    row = _row(**{n: 0.25 for n in FLOAT_FIELDS})
    store.upsert_rows([row])
    stored = store.get_rows("alpha", "bull")
    assert len(stored) == 1  # one row inserted
    _assert_same(stored[0], row)


def test_same_key_replaces_row(tmp_path):
    store = _store(tmp_path)
    store.upsert_rows([_row(**{n: 0.25 for n in FLOAT_FIELDS})])
    new = _row(**{n: 0.75 for n in FLOAT_FIELDS})
    assert store.upsert_rows([new]) == 1  # one row written, as a replacement
    assert store.row_count() == 1  # 1 existing, same key, so still 1
    _assert_same(store.get_rows("alpha", "bull")[0], new)


def test_upsert_keeps_unrelated_rows(tmp_path):
    store = _store(tmp_path)
    first = [_row("alpha", "bull"), _row("beta", "bear")]
    store.upsert_rows(first)
    assert store.upsert_rows([_row("gamma", "bull")]) == 1  # one row in batch
    assert store.row_count() == 3  # 2 + 1
    assert store.strategy_ids() == ["alpha", "beta", "gamma"]
    _assert_same(store.get_rows("beta", "bear")[0], first[1])


def test_key_uses_both_strategy_and_regime(tmp_path):
    store = _store(tmp_path)
    store.upsert_rows([_row("alpha", "bull")])
    store.upsert_rows([_row("alpha", "bear")])
    store.upsert_rows([_row("beta", "bull")])
    assert store.row_count() == 3  # (alpha,bull), (alpha,bear), (beta,bull)


def test_mixed_insert_and_replace(tmp_path):
    store = _store(tmp_path)
    store.upsert_rows([_row("alpha", "bull")])
    written = store.upsert_rows([_row("alpha", "bull"), _row("beta", "bull")])
    assert written == 2  # 1 replaced + 1 inserted
    assert store.row_count() == 2  # 1 + 1 new key


def test_accepts_tuple_of_rows(tmp_path):
    store = _store(tmp_path)
    assert store.upsert_rows((_row("alpha"), _row("beta"))) == 2  # two rows


def test_empty_batch_writes_nothing(tmp_path):
    store = _store(tmp_path)
    assert store.upsert_rows([]) == 0  # no rows
    assert store.row_count() == 0


def test_rows_persist_across_instances(tmp_path):
    row = _row()
    _store(tmp_path).upsert_rows([row])
    stored = _store(tmp_path).get_rows()
    assert len(stored) == 1  # one row persisted
    _assert_same(stored[0], row)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, np.float64("nan"), np.float64("inf")])
@pytest.mark.parametrize("field", FLOAT_FIELDS)
def test_non_finite_field_raises_value_error(tmp_path, field, bad):
    store = _store(tmp_path)
    with pytest.raises(ValueError):
        store.upsert_rows([_row(**{field: bad})])
    assert store.row_count() == 0  # the only row is invalid


@pytest.mark.parametrize("field", FLOAT_FIELDS)
def test_one_bad_row_among_good_rows_raises(tmp_path, field):
    store = _store(tmp_path)
    with pytest.raises(ValueError):
        store.upsert_rows([_row("alpha"), _row("beta", **{field: math.nan})])


@pytest.mark.parametrize("field", FLOAT_FIELDS)
def test_rejected_replacement_keeps_old_row(tmp_path, field):
    store = _store(tmp_path)
    old = _row()
    store.upsert_rows([old])
    with pytest.raises(ValueError):
        store.upsert_rows([_row(**{field: math.inf})])
    assert store.row_count() == 1  # original only
    _assert_same(store.get_rows()[0], old)


# NOT SETTLED: a batch mixing valid and NaN/Inf rows raises, but should the valid rows be written or should the whole batch be rejected atomically?
# NOT SETTLED: when one batch repeats a (strategy_id, regime) key, should the returned count be input rows or distinct stored rows?
