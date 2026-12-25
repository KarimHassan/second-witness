import importlib
import uuid

import pytest

from backend.services.ledger import delete_transactions_where

ledger = importlib.import_module("backend.services.ledger")


def _forbid_store_delete(monkeypatch):
    """Keep refusal tests from deleting anything if a guard is broken."""

    def fail(*args, **kwargs):
        raise AssertionError("bulk_delete_where was reached despite a guard")

    # If this attribute is missing, the test fails here, before any delete call.
    monkeypatch.setattr(ledger.transactions, "bulk_delete_where", fail)


def _impossible_filters():
    # Several independent filters, so that one ignored filter cannot widen the delete.
    token = uuid.uuid4().hex
    return {
        "date_from": "1800-01-02",
        "date_to": "1800-01-01",  # ends before it starts
        "account_id": f"no-such-account-{token}",
        "batch_id": f"no-such-batch-{token}",
    }


def test_no_filters_is_refused(monkeypatch):
    _forbid_store_delete(monkeypatch)
    with pytest.raises(Exception) as excinfo:
        delete_transactions_where()
    assert type(excinfo.value).__name__ == "MissingFilterError"


def test_explicit_none_filters_are_refused(monkeypatch):
    _forbid_store_delete(monkeypatch)
    with pytest.raises(Exception) as excinfo:
        delete_transactions_where(
            date_from=None,
            date_to=None,
            account_id=None,
            kind=None,
            category=None,
            batch_id=None,
        )
    assert type(excinfo.value).__name__ == "MissingFilterError"


def test_meta_out_does_not_count_as_a_filter(monkeypatch):
    _forbid_store_delete(monkeypatch)
    with pytest.raises(Exception) as excinfo:
        delete_transactions_where(meta_out={})
    assert type(excinfo.value).__name__ == "MissingFilterError"


def test_unresolvable_category_is_refused(monkeypatch):
    _forbid_store_delete(monkeypatch)
    with pytest.raises(Exception) as excinfo:
        delete_transactions_where(category=f"no-such-category-{uuid.uuid4().hex}")
    assert type(excinfo.value).__name__ == "ValidationError"


def test_unresolvable_category_is_refused_with_other_filters(monkeypatch):
    _forbid_store_delete(monkeypatch)
    with pytest.raises(Exception) as excinfo:
        delete_transactions_where(
            category=f"no-such-category-{uuid.uuid4().hex}",
            **_impossible_filters(),
        )
    assert type(excinfo.value).__name__ == "ValidationError"


def test_filters_are_keyword_only(monkeypatch):
    _forbid_store_delete(monkeypatch)
    with pytest.raises(TypeError):
        delete_transactions_where("1800-01-01")


def test_no_matching_rows_returns_zero():
    result = delete_transactions_where(**_impossible_filters())
    assert isinstance(result, int)
    assert result == 0  # 0 matching rows - 0 spared rows = 0 deleted


def test_no_matching_rows_with_meta_out_returns_zero():
    result = delete_transactions_where(meta_out={}, **_impossible_filters())
    assert result == 0  # 0 matching rows - 0 spared rows = 0 deleted


# NOT SETTLED: When batch_id is combined with other filters, only part of an import may be deleted; should that still count as a rollback that keeps identities unremembered and links unreleased?
# NOT SETTLED: The form of meta_out["released_links"] is not stated; is it a count or a collection of links, and is the key present when nothing was released?
