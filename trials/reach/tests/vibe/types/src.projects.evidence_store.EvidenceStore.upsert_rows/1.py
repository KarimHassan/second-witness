import dataclasses

import numpy as np
import pytest

from src.projects.evidence_models import EvidenceRow
from src.projects.evidence_store import EvidenceStore

FLOAT_FIELDS = (
    "position_size",
    "return_in_regime",
    "benchmark_in_regime",
    "excess_in_regime",
    "sharpe_in_regime",
    "max_drawdown_in_regime",
    "breakeven_fee_bps",
)


def make_store(tmp_path):
    return EvidenceStore(tmp_path / "evidence.db")


def full_row(strategy_id="alpha", regime="bull", **overrides):
    values = dict(
        strategy_id=strategy_id,
        regime=regime,
        trades_in_regime=12,
        position_size=0.5,
        return_in_regime=0.083,
        benchmark_in_regime=0.05,
        excess_in_regime=0.033,  # 0.083 - 0.05 = 0.033
        sharpe_in_regime=1.25,
        max_drawdown_in_regime=-0.12,
        date_ranges=("2020-01-01..2020-06-30", "2021-01-01..2021-03-31"),
        breakeven_fee_bps=17.5,
        cost_sensitive=True,
        warnings=("small sample", "single venue"),
        last_verified="2026-01-15",
        evidence_stage="hypothesis",
        provenance="run-001",
        regime_definition="trend above moving average",
        definition_sha256="ab" * 32,
    )
    values.update(overrides)
    return EvidenceRow(**values)


def test_upsert_returns_number_of_rows_written(tmp_path):
    store = make_store(tmp_path)
    rows = [
        full_row("alpha", "bull"),
        full_row("alpha", "bear"),
        full_row("beta", "bull"),
    ]
    assert store.upsert_rows(rows) == 3  # three distinct keys
    assert store.row_count() == 3  # 0 before + 3 inserted


def test_upsert_round_trips_every_field(tmp_path):
    store = make_store(tmp_path)
    row = full_row()
    store.upsert_rows([row])
    assert store.get_rows() == [row]


def test_upsert_round_trips_unrecorded_optional_fields_as_none(tmp_path):
    store = make_store(tmp_path)
    row = EvidenceRow(strategy_id="alpha", regime="bull", trades_in_regime=3)
    assert store.upsert_rows([row]) == 1  # one row
    stored = store.get_rows()
    assert len(stored) == 1  # one row
    for name in FLOAT_FIELDS:
        assert getattr(stored[0], name) is None
    assert stored[0].definition_sha256 is None


def test_upsert_replaces_row_with_same_key(tmp_path):
    store = make_store(tmp_path)
    store.upsert_rows([full_row(trades_in_regime=12)])
    new = full_row(trades_in_regime=40, return_in_regime=-0.02, warnings=())
    assert store.upsert_rows([new]) == 1  # one row written (a replacement)
    assert store.row_count() == 1  # same key, so still one
    assert store.get_rows() == [new]


def test_upsert_replacement_can_clear_optional_values(tmp_path):
    store = make_store(tmp_path)
    store.upsert_rows([full_row()])
    new = EvidenceRow(strategy_id="alpha", regime="bull", trades_in_regime=1)
    store.upsert_rows([new])
    stored = store.get_rows()
    assert len(stored) == 1  # same key
    for name in FLOAT_FIELDS:
        assert getattr(stored[0], name) is None


def test_upsert_keys_on_both_strategy_and_regime(tmp_path):
    store = make_store(tmp_path)
    first = full_row("alpha", "bull")
    store.upsert_rows([first])
    store.upsert_rows([full_row("alpha", "bear"), full_row("beta", "bull")])
    assert store.row_count() == 3  # 1 + 2 distinct keys
    assert store.get_rows("alpha", "bull") == [first]


def test_upsert_keeps_rows_not_in_batch(tmp_path):
    store = make_store(tmp_path)
    old = full_row("alpha", "bull")
    new = full_row("beta", "bear")
    store.upsert_rows([old])
    store.upsert_rows([new])
    # ordered by (strategy_id, regime): alpha before beta
    assert store.get_rows() == [old, new]


def test_upsert_mixed_insert_and_replace_count(tmp_path):
    store = make_store(tmp_path)
    store.upsert_rows([full_row("alpha", "bull")])
    written = store.upsert_rows(
        [full_row("alpha", "bull", trades_in_regime=99), full_row("beta", "bull")]
    )
    assert written == 2  # 1 replaced + 1 inserted
    assert store.row_count() == 2  # 1 existing + 1 new key
    assert store.get_rows("alpha", "bull")[0].trades_in_regime == 99


def test_upsert_duplicate_keys_in_batch_store_one_row(tmp_path):
    store = make_store(tmp_path)
    store.upsert_rows(
        [full_row(trades_in_regime=1), full_row(trades_in_regime=2)]
    )
    assert store.row_count() == 1  # one distinct (strategy_id, regime)


def test_upsert_persists_across_instances(tmp_path):
    row = full_row()
    make_store(tmp_path).upsert_rows([row])
    assert make_store(tmp_path).get_rows() == [row]


@pytest.mark.parametrize("field", FLOAT_FIELDS)
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_upsert_rejects_non_finite_values(tmp_path, field, bad):
    store = make_store(tmp_path)
    row = dataclasses.replace(full_row(), **{field: float(bad)})
    with pytest.raises(ValueError):
        store.upsert_rows([row])
    assert store.row_count() == 0  # the only row is invalid


def test_upsert_rejects_numpy_float_nan(tmp_path):
    store = make_store(tmp_path)
    with pytest.raises(ValueError):
        store.upsert_rows([full_row(sharpe_in_regime=np.float64("nan"))])


def test_upsert_rejected_replacement_keeps_existing_row(tmp_path):
    store = make_store(tmp_path)
    original = full_row()
    store.upsert_rows([original])
    with pytest.raises(ValueError):
        store.upsert_rows([full_row(return_in_regime=float("nan"))])
    assert store.get_rows() == [original]


# NOT SETTLED: a batch mixing valid rows with a NaN/Inf row raises ValueError, but should the valid rows be written or the whole batch rejected?
# NOT SETTLED: when one batch repeats a (strategy_id, regime) key, should the returned count be input rows or distinct rows stored, and must the last one win?
