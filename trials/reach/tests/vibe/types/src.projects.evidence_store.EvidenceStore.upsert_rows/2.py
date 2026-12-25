import dataclasses

import numpy as np
import pytest

from src.projects.evidence_models import EvidenceRow
from src.projects.evidence_store import EvidenceStore

FLOAT_FIELDS = [
    "position_size",
    "return_in_regime",
    "benchmark_in_regime",
    "excess_in_regime",
    "sharpe_in_regime",
    "max_drawdown_in_regime",
    "breakeven_fee_bps",
]


def make_store(tmp_path):
    return EvidenceStore(tmp_path / "evidence.db")


def make_row(strategy_id="alpha", regime="bull", trades=10, **kwargs):
    return EvidenceRow(
        strategy_id=strategy_id, regime=regime, trades_in_regime=trades, **kwargs
    )


def full_row():
    return make_row(
        position_size=0.5,
        return_in_regime=0.083,
        benchmark_in_regime=0.05,
        excess_in_regime=0.033,  # 0.083 - 0.05 = 0.033
        sharpe_in_regime=1.2,
        max_drawdown_in_regime=-0.11,
        date_ranges=("2020-01-01/2020-06-30", "2021-01-01/2021-03-31"),
        breakeven_fee_bps=12.5,
        cost_sensitive=True,
        warnings=("small sample", "single window"),
        last_verified="2026-01-15",
        provenance="run-001",
        regime_definition="trend above moving average",
        definition_sha256="a" * 64,
    )


def test_insert_returns_number_of_rows_written(tmp_path):
    store = make_store(tmp_path)
    rows = [
        make_row("alpha", "bull"),
        make_row("alpha", "bear"),
        make_row("beta", "bull"),
    ]
    assert store.upsert_rows(rows) == 3  # three distinct keys
    assert store.row_count() == 3  # 0 + 3


def test_all_fields_round_trip(tmp_path):
    store = make_store(tmp_path)
    row = full_row()
    assert store.upsert_rows([row]) == 1  # one row
    assert store.get_rows() == [row]


def test_unrecorded_optional_fields_stay_none(tmp_path):
    store = make_store(tmp_path)
    store.upsert_rows([make_row()])
    (stored,) = store.get_rows()
    for name in FLOAT_FIELDS:
        assert getattr(stored, name) is None
    assert stored.definition_sha256 is None


def test_existing_key_is_replaced(tmp_path):
    store = make_store(tmp_path)
    old = make_row(trades=10, return_in_regime=0.01)
    new = make_row(trades=25, return_in_regime=-0.02)
    store.upsert_rows([old])
    assert store.upsert_rows([new]) == 1  # one row written by replacement
    assert store.row_count() == 1  # same (alpha, bull) key
    assert store.get_rows() == [new]


def test_replacement_does_not_keep_old_optional_values(tmp_path):
    store = make_store(tmp_path)
    store.upsert_rows([full_row()])
    sparse = make_row(trades=3)
    store.upsert_rows([sparse])
    assert store.get_rows() == [sparse]


def test_upsert_preserves_other_rows(tmp_path):
    store = make_store(tmp_path)
    keep_a = make_row("alpha", "bear", trades=1)
    keep_b = make_row("beta", "bull", trades=2)
    target = make_row("alpha", "bull", trades=3)
    store.upsert_rows([keep_a, keep_b, target])
    updated = make_row("alpha", "bull", trades=30)
    added = make_row("beta", "bear", trades=4)
    assert store.upsert_rows([updated, added]) == 2  # 1 replaced + 1 inserted
    assert store.row_count() == 4  # 3 + 1 new key
    # ordered by (strategy_id, regime)
    assert store.get_rows() == [keep_a, updated, added, keep_b]


def test_empty_batch_writes_nothing(tmp_path):
    store = make_store(tmp_path)
    existing = make_row()
    store.upsert_rows([existing])
    assert store.upsert_rows([]) == 0  # no rows supplied
    assert store.get_rows() == [existing]


def test_rows_persist_across_instances(tmp_path):
    row = full_row()
    make_store(tmp_path).upsert_rows([row])
    assert make_store(tmp_path).get_rows() == [row]


@pytest.mark.parametrize("field", FLOAT_FIELDS)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_value_raises(tmp_path, field, bad):
    store = make_store(tmp_path)
    row = dataclasses.replace(full_row(), **{field: bad})
    with pytest.raises(ValueError):
        store.upsert_rows([row])
    assert store.row_count() == 0  # the only row was invalid


@pytest.mark.parametrize("bad", [np.float64("nan"), np.float32("inf")])
def test_numpy_non_finite_value_raises(tmp_path, bad):
    store = make_store(tmp_path)
    with pytest.raises(ValueError):
        store.upsert_rows([make_row(sharpe_in_regime=bad)])


def test_invalid_row_later_in_batch_raises(tmp_path):
    store = make_store(tmp_path)
    good = make_row("alpha", "bull")
    bad = make_row("beta", "bear", return_in_regime=float("nan"))
    with pytest.raises(ValueError):
        store.upsert_rows([good, bad])


def test_invalid_replacement_leaves_existing_row(tmp_path):
    store = make_store(tmp_path)
    original = full_row()
    store.upsert_rows([original])
    bad = dataclasses.replace(original, return_in_regime=float("inf"))
    with pytest.raises(ValueError):
        store.upsert_rows([bad])
    assert store.get_rows() == [original]


# NOT SETTLED: a batch mixing valid and NaN/Inf rows raises, but atomicity is not stated for upsert_rows; should the valid rows be written or none of them?
# NOT SETTLED: with a repeated (strategy_id, regime) key in one batch, does "number of rows written" count input rows or distinct stored keys?
